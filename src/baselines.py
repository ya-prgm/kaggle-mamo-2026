import numpy as np
import pandas as pd


class BaselineForecaster:

    @staticmethod
    def predict_seasonal_naive(history_df: pd.DataFrame, h_cols: list, target_months: list) -> pd.DataFrame:
        preds = []
        for h, tm in enumerate(target_months, start=1):
            idx_s = -13 + h
            col_s = h_cols[idx_s]
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': history_df[col_s].values
            })
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])
        return pd.concat(preds, ignore_index=True)

    @staticmethod
    def predict_last_month(history_df: pd.DataFrame, h_cols: list, target_months: list) -> pd.DataFrame:
        last_col = h_cols[-1]
        preds = []
        for tm in target_months:
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': history_df[last_col].values
            })
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])
        return pd.concat(preds, ignore_index=True)

    @staticmethod
    def predict_rolling_mean_12m(history_df: pd.DataFrame, h_cols: list, target_months: list) -> pd.DataFrame:
        m12_cols = h_cols[-12:]
        mean_val = history_df[m12_cols].mean(axis=1).values
        preds = []
        for tm in target_months:
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': mean_val
            })
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])
        return pd.concat(preds, ignore_index=True)
