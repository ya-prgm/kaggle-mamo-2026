import os
import time
import numpy as np
import pandas as pd

import evaluate_sku as eval_sku
from src.models import EnsembleDemandForecaster

RANDOM_SEED = 42
TARGET_MONTHS = ['2021-12', '2022-01', '2022-02']


def main():
    start_time = time.time()
    np.random.seed(RANDOM_SEED)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, 'data', 'train.csv')
    sample_sub_path = os.path.join(base_dir, 'data', 'sample_submission.csv')
    out_path = os.path.join(base_dir, 'submission.csv')

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Файл {train_path} не найден. Положи train.csv в папку data/")

    train_df = pd.read_csv(train_path)
    month_cols = eval_sku._get_month_columns(train_df)
    print(f"Данные: {len(train_df)} SKU, {month_cols[0]}..{month_cols[-1]} ({len(month_cols)} мес.)")

    full_cutoffs = [
        m for m in month_cols
        if month_cols.index(m) >= 12 and month_cols.index(m) <= len(month_cols) - 4
    ]

    print("Обучаю ансамбль на всей истории...")
    forecaster = EnsembleDemandForecaster(random_state=RANDOM_SEED)
    forecaster.fit(train_df, full_cutoffs, eval_sku.split_history)
    sub_df = forecaster.predict(train_df, TARGET_MONTHS)

    if os.path.exists(sample_sub_path):
        sample_sub = pd.read_csv(sample_sub_path)
        sub_df = sample_sub[['id']].merge(sub_df, on='id', how='left')

    if sub_df['prediction'].isna().any():
        raise ValueError("После объединения с sample_submission появились пропуски NaN")

    sub_df['prediction'] = np.clip(sub_df['prediction'].to_numpy(dtype=float), 0.0, None)
    sub_df.to_csv(out_path, index=False)

    elapsed = time.time() - start_time
    print(f"Готово: {out_path}")
    print(
        f"Строк: {len(sub_df)} | NaN: {sub_df['prediction'].isna().sum()} | "
        f"<0: {(sub_df['prediction'] < 0).sum()} | "
        f"мин/среднее/макс: {sub_df['prediction'].min():.2f} / "
        f"{sub_df['prediction'].mean():.2f} / {sub_df['prediction'].max():.2f}"
    )
    print(f"Время: {elapsed:.1f} сек")


if __name__ == '__main__':
    main()
