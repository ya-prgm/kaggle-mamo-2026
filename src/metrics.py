import numpy as np
import pandas as pd

SEASON_LENGTH = 12  # сезонность - 12 месяцев или один год


def calculate_wape(actuals: np.ndarray, predictions: np.ndarray) -> float:
    # перевожу факт и прогноз в обычные массивы чисел
    actuals = np.asarray(actuals, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    # знаменатель формулы - сумма всех реальных продаж
    denom = np.abs(actuals).sum()
    if denom == 0:  # защита от деления на ноль
        raise ValueError("Сумма модулей фактических значений равна нулю, WAPE не определён.")
    # wape - сумма ошибок по модулю деленная на сумму реальных продаж
    return float(np.abs(actuals - predictions).sum() / denom)


def calculate_mase_per_sku(history_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.Series:
    # беру колонки с месяцами - их имена начинаются на 20
    month_cols = [c for c in history_df.columns if c[:2] == '20']
    # превращаю продажи по месяцам в таблицу чисел
    values = history_df[month_cols].to_numpy(dtype=float)
    # годовые скачки - разница между продажами и тем же месяцем год назад
    seasonal_diffs = np.abs(values[:, SEASON_LENGTH:] - values[:, :-SEASON_LENGTH])
    # средний сезонный скачок для каждого товара - это база для сравнения
    scale = pd.Series(seasonal_diffs.mean(axis=1), index=history_df['sku'].to_numpy())
    # оставляю товары с ненулевым скачком чтобы не делить на ноль
    scale = scale[scale > 0]

    # достаю номер товара sku и считаю ошибку по модулю на каждой строке
    errors = eval_df.assign(
        sku=eval_df['id'].str.split('_').str[0].astype(int),
        error=(eval_df['actual'] - eval_df['prediction']).abs()
    )
    # средняя ошибка модели по каждому товару отдельно
    mean_errors = errors.groupby('sku')['error'].mean()
    # mase - ошибка модели деленная на средний годовой скачок
    # если mase меньше 1 - модель точнее простого повтора прошлого года
    mase = mean_errors.reindex(scale.index) / scale
    return mase.rename('mase').rename_axis('sku')
