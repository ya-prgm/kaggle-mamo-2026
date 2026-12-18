import numpy as np
import pandas as pd


class BaselineForecaster:
    # бейзлайны - три простые базовые модели для сравнения с ансамблем

    @staticmethod
    def predict_seasonal_naive(history_df: pd.DataFrame, h_cols: list, target_months: list) -> pd.DataFrame:
        # сезонный бейзлайн - берет продажи ровно год назад на 12 месяцев назад
        preds = []
        # иду по шагам прогноза h - на 1, 2 и 3 месяца вперед
        for h, tm in enumerate(target_months, start=1):
            # считаю индекс столбца ровно за 12 месяцев до нужного месяца
            idx_s = -13 + h
            col_s = h_cols[idx_s]
            # собираю таблицу с номером товара, месяцем и прошлогодним значением
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': history_df[col_s].values
            })
            # id - ключ вида товар_месяц для проверки и отправки на kaggle
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])
        # соединяю прогнозы за 3 месяца в одну общую таблицу
        return pd.concat(preds, ignore_index=True)

    @staticmethod
    def predict_last_month(history_df: pd.DataFrame, h_cols: list, target_months: list) -> pd.DataFrame:
        # бейзлайн последнего месяца - копирует свежий месяц на все 3 шага вперед
        last_col = h_cols[-1]
        preds = []
        for tm in target_months:
            # подставляю продажи самого последнего известного месяца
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
        # бейзлайн среднего за год - средние продажи товара за последние 12 месяцев
        m12_cols = h_cols[-12:]
        mean_val = history_df[m12_cols].mean(axis=1).values
        preds = []
        for tm in target_months:
            # ставлю это годовое среднее на каждый из 3 будущих месяцев
            df_h = pd.DataFrame({
                'sku': history_df['sku'],
                'month': tm,
                'prediction': mean_val
            })
            df_h['id'] = df_h['sku'].astype(str) + '_' + tm
            preds.append(df_h[['id', 'prediction']])
        return pd.concat(preds, ignore_index=True)
