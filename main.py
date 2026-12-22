import os
import time
import numpy as np
import pandas as pd

import evaluate_sku as eval_sku
from src.metrics import calculate_wape, calculate_mase_per_sku
from src.baselines import BaselineForecaster
from src.models import EnsembleDemandForecaster, HAS_LIGHTGBM

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def main():
    start_time = time.time()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(base_dir, 'data', 'train.csv')
    sub_path = os.path.join(base_dir, 'submission.csv')

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Файл {train_path} не найден")

    train_df = pd.read_csv(train_path)
    month_cols = eval_sku._get_month_columns(train_df)

    engine = 'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoosting (медленно)'
    print(f"Данные: data/train.csv | {train_df['sku'].nunique():,} SKU | {month_cols[0]}..{month_cols[-1]} ({len(month_cols)} мес) | движок: {engine}")

    validation_cutoffs = ['2020-11', '2021-02', '2021-05', '2021-08']
    results_summary = []

    print("\nВалидация (4 среза, горизонт 3 мес):")
    print(f"{'Срез':<8} | {'Год назад':<9} | {'Посл. мес':<9} | {'Ср. 12м':<7} | {'Ансамбль':<14} | {'MASE'}")
    print("-" * 70)

    for cutoff in validation_cutoffs:
        hist_val, actuals_val = eval_sku.split_history(train_df, cutoff)
        h_cols_val = eval_sku._get_month_columns(hist_val)
        target_months_val = actuals_val['id'].str.split('_').str[1].unique().tolist()

        p_b1 = BaselineForecaster.predict_seasonal_naive(hist_val, h_cols_val, target_months_val)
        p_b2 = BaselineForecaster.predict_last_month(hist_val, h_cols_val, target_months_val)
        p_b3 = BaselineForecaster.predict_rolling_mean_12m(hist_val, h_cols_val, target_months_val)

        eval_b1 = eval_sku.build_evaluation(actuals_val, p_b1)
        eval_b2 = eval_sku.build_evaluation(actuals_val, p_b2)
        eval_b3 = eval_sku.build_evaluation(actuals_val, p_b3)

        wape_b1 = calculate_wape(eval_b1['actual'], eval_b1['prediction'])
        wape_b2 = calculate_wape(eval_b2['actual'], eval_b2['prediction'])
        wape_b3 = calculate_wape(eval_b3['actual'], eval_b3['prediction'])

        # оставляем запас минимум 12 мес до среза и 3 после чтобы не залезть в валидацию
        train_cutoffs = [m for m in month_cols if m in h_cols_val and h_cols_val.index(m) >= 12 and h_cols_val.index(m) <= len(h_cols_val) - 4]
        forecaster = EnsembleDemandForecaster(random_state=RANDOM_SEED)
        forecaster.fit(train_df, train_cutoffs, eval_sku.split_history)
        p_model = forecaster.predict(hist_val, target_months_val)

        eval_model = eval_sku.build_evaluation(actuals_val, p_model)
        wape_model = calculate_wape(eval_model['actual'], eval_model['prediction'])
        mase_series = calculate_mase_per_sku(hist_val, eval_model)

        model_cell = f"{wape_model:.4f} ({wape_model:.1%})"
        print(f"{cutoff:<8} | {wape_b1:<9.4f} | {wape_b2:<9.4f} | {wape_b3:<7.4f} | {model_cell:<14} | {mase_series.median():.2f}")
        results_summary.append({
            'cutoff': cutoff,
            'b1_seasonal': wape_b1,
            'b2_last_month': wape_b2,
            'b3_mean_12m': wape_b3,
            'model_wape': wape_model,
            'model_mase_median': mase_series.median(),
            'model_mase_under_1': (mase_series < 1.0).mean()
        })

    avg_b1 = np.mean([r['b1_seasonal'] for r in results_summary])
    avg_b2 = np.mean([r['b2_last_month'] for r in results_summary])
    avg_b3 = np.mean([r['b3_mean_12m'] for r in results_summary])
    avg_model = np.mean([r['model_wape'] for r in results_summary])
    avg_mase = np.mean([r['model_mase_median'] for r in results_summary])
    avg_under1 = np.mean([r['model_mase_under_1'] for r in results_summary])
    best_base = min(avg_b1, avg_b2, avg_b3)

    print("-" * 70)
    avg_cell = f"{avg_model:.4f} ({avg_model:.1%})"
    print(f"{'Среднее':<8} | {avg_b1:<9.4f} | {avg_b2:<9.4f} | {avg_b3:<7.4f} | {avg_cell:<14} | {avg_mase:.2f}")
    print("-" * 70)
    print(f"Итог: WAPE {avg_model:.4f} vs лучший baseline {best_base:.4f} (-{(1 - avg_model / best_base):.1%}), MASE < 1 у {avg_under1:.1%} SKU")

    full_train_cutoffs = [m for m in month_cols if month_cols.index(m) >= 12 and month_cols.index(m) <= len(month_cols) - 4]
    target_test_months = ['2021-12', '2022-01', '2022-02']

    final_forecaster = EnsembleDemandForecaster(random_state=RANDOM_SEED)
    final_forecaster.fit(train_df, full_train_cutoffs, eval_sku.split_history)
    sub_df = final_forecaster.predict(train_df, target_test_months)

    sample_sub_path = os.path.join(base_dir, 'data', 'sample_submission.csv')
    if os.path.exists(sample_sub_path):
        sample_sub = pd.read_csv(sample_sub_path)
        sub_df = sample_sub[['id']].merge(sub_df, on='id', how='left')

    sub_df.to_csv(sub_path, index=False)
    elapsed = time.time() - start_time

    print(f"\nПрогноз {target_test_months[0]}..{target_test_months[-1]} -> {sub_path}")
    print(f"Строк: {len(sub_df):,} | NaN: {sub_df['prediction'].isna().sum()} | <0: {(sub_df['prediction'] < 0).sum()} | Время: {elapsed:.2f} сек")


if __name__ == '__main__':
    main()
