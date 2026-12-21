import numpy as np
import pandas as pd

SEASON_LENGTH = 12


def calculate_wape(actuals: np.ndarray, predictions: np.ndarray) -> float:
    actuals = np.asarray(actuals, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    denom = np.abs(actuals).sum()
    if denom == 0:
        raise ValueError("Сумма модулей фактических значений равна нулю, WAPE не определён.")
    return float(np.abs(actuals - predictions).sum() / denom)


def calculate_mase_per_sku(history_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.Series:
    month_cols = [c for c in history_df.columns if c[:2] == '20']
    values = history_df[month_cols].to_numpy(dtype=float)
    seasonal_diffs = np.abs(values[:, SEASON_LENGTH:] - values[:, :-SEASON_LENGTH])
    scale = pd.Series(seasonal_diffs.mean(axis=1), index=history_df['sku'].to_numpy())
    # выкидываем товары с нулевым годовым скачком иначе деление на ноль
    scale = scale[scale > 0]

    errors = eval_df.assign(
        sku=eval_df['id'].str.split('_').str[0].astype(int),
        error=(eval_df['actual'] - eval_df['prediction']).abs()
    )
    mean_errors = errors.groupby('sku')['error'].mean()
    mase = mean_errors.reindex(scale.index) / scale
    return mase.rename('mase').rename_axis('sku')
