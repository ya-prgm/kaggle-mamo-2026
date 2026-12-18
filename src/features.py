import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

# производственный календарь рф - число рабочих дней в каждом месяце с 2019 по начало 2022 года
RU_WORKDAYS = {
    '2019-01': 17, '2019-02': 20, '2019-03': 20, '2019-04': 22, '2019-05': 18, '2019-06': 19,
    '2019-07': 23, '2019-08': 22, '2019-09': 21, '2019-10': 23, '2019-11': 20, '2019-12': 22,
    '2020-01': 17, '2020-02': 19, '2020-03': 21, '2020-04': 22, '2020-05': 17, '2020-06': 20,
    '2020-07': 22, '2020-08': 21, '2020-09': 22, '2020-10': 22, '2020-11': 20, '2020-12': 23,
    '2021-01': 15, '2021-02': 19, '2021-03': 22, '2021-04': 22, '2021-05': 19, '2021-06': 21,
    '2021-07': 22, '2021-08': 22, '2021-09': 22, '2021-10': 21, '2021-11': 20,
    '2021-12': 22, '2022-01': 16, '2022-02': 19,
}


class FeatureExtractor:
    # генератор фичей - считает индивидуальную сезонность товара, календарь и медианные лаги

    def __init__(self):
        # encoder - переводит текстовые единицы измерения в числа, а незнакомые в -1
        self.encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        self.fitted = False

    def fit(self, train_df: pd.DataFrame):
        # запоминаю словарь всех единиц измерения из обучающей таблицы
        self.encoder.fit(train_df[['unit']])
        self.fitted = True
        return self

    def transform(self, history_df: pd.DataFrame, h_cols: list, horizon_step: int, target_month_str: str):
        # если кодировщик еще не обучен - обучаем его на текущей таблице
        if not self.fitted:
            self.fit(history_df)

        # беру матрицу продаж и обрезаю отрицательные возвраты в ноль
        vals = np.clip(history_df[h_cols].to_numpy(dtype=float), 0.0, None)
        n_sku, n_t = vals.shape
        m_nums = np.array([int(c.split('-')[1]) for c in h_cols])
        tm_num = int(target_month_str.split('-')[1])
        last_m_num = m_nums[-1]

        # средние и медианы за последние 3, 6 и 12 месяцев
        w12 = min(12, n_t)
        w6 = min(6, n_t)
        mean12 = vals[:, -w12:].mean(axis=1)
        med12 = np.median(vals[:, -w12:], axis=1)
        mean6 = vals[:, -w6:].mean(axis=1)
        med6 = np.median(vals[:, -w6:], axis=1)
        mean3 = vals[:, -3:].mean(axis=1)
        med3 = np.median(vals[:, -3:], axis=1)
        # scale - годовой масштаб товара для приведения всех объемов к одному уровню
        scale = mean12 + 1.0

        # экспоненциальное сглаживание свежих месяцев - быстрое и медленное
        ewm_fast = vals[:, -w12].copy()
        ewm_slow = vals[:, -w12].copy()
        for k in range(-w12 + 1, 0):
            ewm_fast = 0.50 * vals[:, k] + 0.50 * ewm_fast
            ewm_slow = 0.25 * vals[:, k] + 0.75 * ewm_slow
        ewm_fast = 0.50 * vals[:, -1] + 0.50 * ewm_fast
        ewm_slow = 0.25 * vals[:, -1] + 0.75 * ewm_slow

        # считаю сезонный профиль каждого товара от 1 до 12 месяца строго по прошлому
        win = min(12, n_t)
        base_loc = np.zeros_like(vals)
        for t in range(n_t):
            lo = max(0, t - win // 2)
            hi = min(n_t, lo + win)
            lo = max(0, hi - win)
            base_loc[:, t] = vals[:, lo:hi].mean(axis=1)
        rel = vals / np.maximum(base_loc, 1e-5)

        # общий сезонный профиль склада как ориентир для редких товаров
        tot = vals.sum(axis=0)
        tot_b = np.array([
            tot[max(0, min(n_t, max(0, t - win // 2) + win) - win):min(n_t, max(0, t - win // 2) + win)].mean()
            for t in range(n_t)
        ])
        tot_rel = tot / np.maximum(tot_b, 1.0)
        g_seas = np.ones(12)
        for m in range(1, 13):
            mm = m_nums == m
            if np.any(mm):
                g_seas[m - 1] = float(tot_rel[mm].mean())
        g_seas /= g_seas.mean()

        # сглаживаю сезонность каждого товара между его историей и общим профилем склада
        vol_w = (mean12 / (mean12 + 15.0)) * (vals > 0).mean(axis=1)
        sku_s = np.ones((n_sku, 12))
        for m in range(1, 13):
            mm = m_nums == m
            cnt = int(mm.sum())
            if cnt > 0:
                emp = 0.5 * np.median(rel[:, mm], axis=1) + 0.5 * np.mean(rel[:, mm], axis=1)
                w = (cnt / (cnt + 0.5)) * vol_w
                sku_s[:, m - 1] = w * emp + (1.0 - w) * g_seas[m - 1]
            else:
                sku_s[:, m - 1] = g_seas[m - 1]
        sku_s = np.clip(sku_s, 0.05, 5.0)
        sku_s /= sku_s.mean(axis=1, keepdims=True)

        # очищаю продажи от сезонности и перевожу медианный уровень в сезон целевого месяца
        deseas = vals / sku_s[:, m_nums - 1]
        d_last1 = deseas[:, -1]
        d_med3 = np.median(deseas[:, -3:], axis=1)
        d_med6 = np.median(deseas[:, -w6:], axis=1)
        d_med12 = np.median(deseas[:, -w12:], axis=1)
        p_deseas = (0.25 * d_last1 + 0.35 * d_med3 + 0.25 * d_med6 + 0.15 * d_med12) * sku_s[:, tm_num - 1]

        # сезонные лаги за один, два и три года назад
        has_12 = n_t >= 13 - horizon_step
        idx12 = -13 + horizon_step
        y12 = vals[:, idx12] if has_12 else p_deseas
        y13 = vals[:, idx12 - 1] if n_t >= 14 - horizon_step else y12
        y11 = vals[:, idx12 + 1] if has_12 and idx12 + 1 < 0 else vals[:, -1]
        y24 = vals[:, -25 + horizon_step] if n_t >= 25 - horizon_step else y12
        y36 = vals[:, -37 + horizon_step] if n_t >= 37 - horizon_step else y24

        # поправка на число рабочих дней в месяце по производственному календарю
        wd_tm = RU_WORKDAYS.get(target_month_str, 20)
        wd_12 = RU_WORKDAYS.get(h_cols[idx12], 20) if has_12 else 20
        wd_ratio = wd_tm / wd_12

        # медианный годовой темп роста без влияния разовых всплесков
        if n_t >= 18:
            yoy_med = np.clip((med6 + 5.0) / (np.median(vals[:, -18:-12], axis=1) + 5.0), 0.45, 2.0)
        else:
            yoy_med = np.ones(n_sku)
        yoy_d = 1.0 + 0.55 * (yoy_med - 1.0)

        # собираю многолетний сезонный ориентир с учетом роста и рабочих дней
        p_y12_wd = y12 * yoy_d * (1.0 + 0.5 * (wd_ratio - 1.0))
        if n_t >= 25 - horizon_step and n_t >= 24:
            g24 = 1.0 + 0.65 * (np.clip((med12 + 5.0) / (np.median(vals[:, -24:-12], axis=1) + 5.0), 0.4, 2.5) - 1.0)
            if n_t >= 37 - horizon_step and n_t >= 35:
                g36 = 1.0 + 0.65 * (np.clip((med12 + 5.0) / (np.median(vals[:, :12], axis=1) + 5.0), 0.4, 2.8) - 1.0)
                p_multi_seas = 0.55 * p_y12_wd + 0.27 * (y24 * g24) + 0.18 * (y36 * g36)
            else:
                p_multi_seas = 0.68 * p_y12_wd + 0.32 * (y24 * g24)
        else:
            p_multi_seas = p_y12_wd

        # anchor - базовая сезонная опора из прошлых лет и очищенного уровня
        anchor = 0.50 * p_multi_seas + 0.50 * p_deseas
        anchor = np.where(vals[:, -4:].sum(axis=1) == 0, 0.0, anchor)

        # собираю таблицу нормированных признаков для бустинга
        X = pd.DataFrame(index=history_df.index)
        X['sku'] = history_df['sku'].values
        X['unit'] = self.encoder.transform(history_df[['unit']]).astype(int).flatten()
        X['tm'] = tm_num
        X['last_m'] = last_m_num
        X['h'] = horizon_step
        X['wd_tm'] = wd_tm
        X['wd_ratio'] = wd_ratio
        X['g_s_tm'] = g_seas[tm_num - 1]
        X['sku_s_tm'] = sku_s[:, tm_num - 1]
        X['sku_s_ratio'] = sku_s[:, tm_num - 1] / np.maximum(sku_s[:, last_m_num - 1], 0.05)
        X['log_scale'] = np.log1p(mean12)

        # нормированные свежие лаги за полный год, медианы и сглаженные уровни
        for lag in range(1, 13):
            X[f'lag_{lag}_s'] = vals[:, -min(lag, n_t)] / scale
        X['med3_s'] = med3 / scale
        X['med6_s'] = med6 / scale
        X['med12_s'] = med12 / scale
        X['mean3_s'] = mean3 / scale
        X['mean6_s'] = mean6 / scale
        X['ewm_f_s'] = ewm_fast / scale
        X['ewm_s_s'] = ewm_slow / scale
        X['std6_s'] = vals[:, -w6:].std(axis=1) / scale
        X['iqr12_s'] = (np.percentile(vals[:, -w12:], 75, axis=1) - np.percentile(vals[:, -w12:], 25, axis=1)) / scale
        X['log_anchor'] = np.log1p(anchor)

        # нормированные сезонные лаги и очищенные от сезонности признаки
        X['d_last1_s'] = d_last1 / scale
        X['d_med3_s'] = d_med3 / scale
        X['d_med6_s'] = d_med6 / scale
        X['p_deseas_s'] = p_deseas / scale
        X['y12_s'] = y12 / scale
        X['y13_s'] = y13 / scale
        X['y11_s'] = y11 / scale
        X['y24_s'] = y24 / scale
        X['y36_s'] = y36 / scale
        X['p_multi_s'] = p_multi_seas / scale
        X['anchor_s'] = anchor / scale
        X['yoy_med'] = yoy_med
        X['trend_3_6'] = (med3 + 2.0) / (med6 + 2.0)
        X['zero_12'] = (vals[:, -w12:] == 0).mean(axis=1)
        X['has_12'] = float(has_12)

        return X, scale, anchor
