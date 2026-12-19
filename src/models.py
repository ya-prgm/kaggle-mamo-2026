import numpy as np
import pandas as pd
from src.features import FeatureExtractor

# пробую подключить быстрый бустинг lightgbm - иначе берем встроенный sklearn
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_LIGHTGBM = False


class EnsembleDemandForecaster:
    # ансамбль - сочетает прямой и пошаговый рекурсивный прогноз трех медианных моделей бустинга

    def __init__(self, random_state: int = 42, n_estimators: int = 160, learning_rate: float = 0.036):
        # random_state - зерно случайности чтобы результат не плавал при запусках
        self.random_state = random_state
        # n_estimators и learning_rate - число деревьев и шаг обучения бустинга
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        # extractor - генератор признаков с календарем и индивидуальной сезонностью
        self.extractor = FeatureExtractor()
        # три разноглубинные логарифмические модели под каждый шаг горизонта
        self.log_scale_models = {}
        self.log_anchor_models = {}
        self.log_deep_models = {}

    def _create_regressor(self, num_leaves: int, min_child: int, colsample: float, seed_offset: int):
        # mae - ошибка по модулю, она ищет медиану и напрямую минимизирует числитель wape
        if HAS_LIGHTGBM:
            return lgb.LGBMRegressor(
                objective='mae',
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=num_leaves,
                min_child_samples=min_child,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=colsample,
                reg_alpha=1.2,
                reg_lambda=2.5,
                deterministic=True,
                force_col_wise=True,
                random_state=self.random_state + seed_offset,
                n_jobs=-1,
                verbose=-1
            )
        else:
            return HistGradientBoostingRegressor(
                loss='absolute_error',
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_leaf_nodes=num_leaves,
                min_samples_leaf=min_child,
                random_state=self.random_state + seed_offset
            )

    def fit(self, train_df: pd.DataFrame, train_cutoffs: list, split_func):
        # сначала обучаю кодировщик единиц измерения
        self.extractor.fit(train_df)
        month_cols = [c for c in train_df.columns if c[:2] == '20']
        # крайний доступный месяц истории в текущем окне без заглядывания в будущее
        max_avail_idx = month_cols.index(train_cutoffs[-1]) + 3

        # обучаю модели отдельно под каждый горизонт h - на 1, 2 и 3 месяца вперед
        for h in [1, 2, 3]:
            X_list, y_log_sc_list, y_log_anc_list, w_list = [], [], [], []
            # беру все исторические срезы от лета 2019 до самой свежей границы окна
            tr_indices = list(range(7, max_avail_idx + 1 - h))
            for idx_tc in tr_indices:
                target_m = month_cols[idx_tc + h]
                h_sub_cols = month_cols[:idx_tc + 1]
                h_sub = train_df.drop(columns=month_cols[idx_tc + 1:])
                y_sub = np.clip(train_df[target_m].to_numpy(dtype=float), 0.0, None)

                # строю признаки, масштаб товара scale и сезонную опору anchor
                X_sub, scale, anchor = self.extractor.transform(h_sub, h_sub_cols, h, target_m)
                # свежим месяцам даю чуть больший вес, а ранним срезам - меньший
                time_w = 0.45 if idx_tc < 12 else (1.20 if idx_tc >= max_avail_idx + 1 - h - 6 else 1.0)

                X_list.append(X_sub)
                y_log_sc_list.append(np.log1p(y_sub) - np.log1p(scale))
                y_log_anc_list.append(np.log1p(y_sub) - np.log1p(anchor))
                w_list.append(np.power(scale, 0.96) * time_w)

            # склеиваю примеры со всех срезов в общую обучающую выборку
            X_train = pd.concat(X_list, ignore_index=True)
            y_log_sc = np.concatenate(y_log_sc_list)
            y_log_anc = np.concatenate(y_log_anc_list)
            w_train = np.concatenate(w_list)

            # первая модель - медианный бустинг относительно годового масштаба товара
            m_ls = self._create_regressor(31, 25, 0.80, seed_offset=h)
            m_ls.fit(X_train, y_log_sc, sample_weight=w_train)
            self.log_scale_models[h] = m_ls

            # вторая модель - медианный бустинг относительно сезонной опоры товара
            m_la = self._create_regressor(27, 28, 0.80, seed_offset=100 + h)
            m_la.fit(X_train, y_log_anc, sample_weight=w_train)
            self.log_anchor_models[h] = m_la

            # третья модель - более глубокие деревья для сложных переходов спроса
            m_deep = self._create_regressor(47, 20, 0.70, seed_offset=200 + h)
            m_deep.fit(X_train, y_log_sc, sample_weight=w_train)
            self.log_deep_models[h] = m_deep

        return self

    def _predict_horizon(self, hist_df: pd.DataFrame, h_cols: list, h: int, tm: str) -> np.ndarray:
        # считаю прогноз трех моделей для выбранного шага h и переводим обратно из логарифмов
        X_val, scale, anchor = self.extractor.transform(hist_df, h_cols, h, tm)
        p_ls = np.clip(np.expm1(np.clip(self.log_scale_models[h].predict(X_val) + np.log1p(scale), 0.0, 15.0)), 0.0, None)
        p_la = np.clip(np.expm1(np.clip(self.log_anchor_models[h].predict(X_val) + np.log1p(anchor), 0.0, 15.0)), 0.0, None)
        p_dp = np.clip(np.expm1(np.clip(self.log_deep_models[h].predict(X_val) + np.log1p(scale), 0.0, 15.0)), 0.0, None)
        return 0.35 * p_ls + 0.35 * p_la + 0.30 * p_dp

    def predict(self, history_df: pd.DataFrame, target_months: list) -> pd.DataFrame:
        # беру список всех колонок-месяцев из переданной истории
        h_cols = [c for c in history_df.columns if c[:2] == '20']

        # сначала считаю прямой прогноз сразу на 1, 2 и 3 месяца вперед
        p_direct_step = {}
        for h in [1, 2, 3]:
            p_direct_step[h] = self._predict_horizon(history_df, h_cols, h, target_months[h - 1])

        # затем считаю пошаговый рекурсивный прогноз одношаговой моделью подставляя прошлый шаг
        work_df = history_df.copy()
        work_cols = list(h_cols)
        preds = []

        for h in [1, 2, 3]:
            tm = target_months[h - 1]
            if h == 1:
                p_rec = p_direct_step[1]
            else:
                p_rec = self._predict_horizon(work_df, work_cols, 1, tm)

            # смешиваю пошаговый рекурсивный и прямой прогнозы с легкой медианной поправкой
            p_step = np.clip(0.99 * (0.30 * p_direct_step[h] + 0.70 * p_rec), 0.0, None)
            work_df[tm] = p_step
            work_cols.append(tm)

            # собираю таблицу ответа и округляю прогноз до 2 знаков
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': np.round(p_step, 2)
            })
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])

        return pd.concat(preds, ignore_index=True)
