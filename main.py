import os  # работа с путями к файлам
import time  # замер времени работы программы
import numpy as np  # работа с числами и массивами
import pandas as pd  # работа с таблицами

import evaluate_sku as eval_sku  # скрипт проверки - режет историю и сверяет id
from src.metrics import calculate_wape, calculate_mase_per_sku  # функции расчета ошибок wape и mase
from src.baselines import BaselineForecaster  # три простые модели для сравнения
from src.models import EnsembleDemandForecaster  # итоговый ансамбль бустинга и сезонности

RANDOM_SEED = 42  # зерно случайности - чтобы результат не менялся при запусках
np.random.seed(RANDOM_SEED)  # фиксирую случайность в numpy


def main():
    start_time = time.time()  # засекаю время старта

    base_dir = os.path.dirname(os.path.abspath(__file__))  # папка где лежит этот скрипт
    train_path = os.path.join(base_dir, 'data', 'train.csv')  # путь к истории продаж
    sub_path = os.path.join(base_dir, 'submission.csv')  # куда сохраняю итоговый прогноз

    if not os.path.exists(train_path):  # проверяю что файл истории существует
        raise FileNotFoundError(f"Файл {train_path} не найден")  # если файла нет - кидаю ошибку

    train_df = pd.read_csv(train_path)  # читаю таблицу продаж из csv
    month_cols = eval_sku._get_month_columns(train_df)  # достаю имена всех колонок-месяцев

    print(f"Данные: data/train.csv | {train_df['sku'].nunique():,} SKU | {month_cols[0]}..{month_cols[-1]} ({len(month_cols)} мес)")

    # 1 - скользящая проверка на 4 датах из прошлого
    validation_cutoffs = ['2020-11', '2021-02', '2021-05', '2021-08']  # четыре контрольные даты среза
    results_summary = []  # сюда складываю ошибки по каждому срезу

    print("\nВалидация (4 среза, горизонт 3 мес):")
    print(f"{'Срез':<8} | {'Год назад':<9} | {'Посл. мес':<9} | {'Ср. 12м':<7} | {'Ансамбль':<14} | {'MASE'}")
    print("-" * 70)

    for cutoff in validation_cutoffs:  # иду по очереди по каждой контрольной дате
        hist_val, actuals_val = eval_sku.split_history(train_df, cutoff)  # делю на прошлое и будущие 3 месяца
        h_cols_val = eval_sku._get_month_columns(hist_val)  # список месяцев внутри прошлого
        target_months_val = actuals_val['id'].str.split('_').str[1].unique().tolist()  # три целевых месяца для прогноза

        # считаю три простые базы для сравнения
        p_b1 = BaselineForecaster.predict_seasonal_naive(hist_val, h_cols_val, target_months_val)  # база 1 - как год назад
        p_b2 = BaselineForecaster.predict_last_month(hist_val, h_cols_val, target_months_val)  # база 2 - последний известный месяц
        p_b3 = BaselineForecaster.predict_rolling_mean_12m(hist_val, h_cols_val, target_months_val)  # база 3 - среднее за год

        eval_b1 = eval_sku.build_evaluation(actuals_val, p_b1)  # склеиваю факт и базу 1
        eval_b2 = eval_sku.build_evaluation(actuals_val, p_b2)  # склеиваю факт и базу 2
        eval_b3 = eval_sku.build_evaluation(actuals_val, p_b3)  # склеиваю факт и базу 3

        wape_b1 = calculate_wape(eval_b1['actual'], eval_b1['prediction'])  # ошибка wape первой базы
        wape_b2 = calculate_wape(eval_b2['actual'], eval_b2['prediction'])  # ошибка wape второй базы
        wape_b3 = calculate_wape(eval_b3['actual'], eval_b3['prediction'])  # ошибка wape третьей базы

        # train_cutoffs - прошлые срезы с запасом минимум 13 мес до и 3 после
        train_cutoffs = [m for m in month_cols if m in h_cols_val and h_cols_val.index(m) >= 12 and h_cols_val.index(m) <= len(h_cols_val) - 4]
        forecaster = EnsembleDemandForecaster(random_state=RANDOM_SEED)  # создаю модель ансамбля
        forecaster.fit(train_df, train_cutoffs, eval_sku.split_history)  # обучаю ансамбль на прошлых срезах
        p_model = forecaster.predict(hist_val, target_months_val)  # строю прогноз на 3 месяца

        eval_model = eval_sku.build_evaluation(actuals_val, p_model)  # склеиваю факт и прогноз по id
        wape_model = calculate_wape(eval_model['actual'], eval_model['prediction'])  # wape - общая ошибка модели
        mase_series = calculate_mase_per_sku(hist_val, eval_model)  # mase - ошибка товара к сезонному скачку

        model_cell = f"{wape_model:.4f} ({wape_model:.1%})"
        print(f"{cutoff:<8} | {wape_b1:<9.4f} | {wape_b2:<9.4f} | {wape_b3:<7.4f} | {model_cell:<14} | {mase_series.median():.2f}")
        results_summary.append({  # сохраняю метрики текущего среза
            'cutoff': cutoff,  # дата среза
            'b1_seasonal': wape_b1,  # ошибка сезонной базы
            'b2_last_month': wape_b2,  # ошибка последнего месяца
            'b3_mean_12m': wape_b3,  # ошибка среднего за год
            'model_wape': wape_model,  # ошибка ансамбля
            'model_mase_median': mase_series.median(),  # медиана mase по товарам
            'model_mase_under_1': (mase_series < 1.0).mean()  # доля товаров где прогноз точнее года назад
        })

    avg_b1 = np.mean([r['b1_seasonal'] for r in results_summary])  # средняя ошибка базы 1
    avg_b2 = np.mean([r['b2_last_month'] for r in results_summary])  # средняя ошибка базы 2
    avg_b3 = np.mean([r['b3_mean_12m'] for r in results_summary])  # средняя ошибка базы 3
    avg_model = np.mean([r['model_wape'] for r in results_summary])  # средняя ошибка ансамбля
    avg_mase = np.mean([r['model_mase_median'] for r in results_summary])  # средняя медиана mase
    avg_under1 = np.mean([r['model_mase_under_1'] for r in results_summary])  # средняя доля товаров с хорошим mase
    best_base = min(avg_b1, avg_b2, avg_b3)  # ошибка лучшей из трех простых моделей

    print("-" * 70)
    avg_cell = f"{avg_model:.4f} ({avg_model:.1%})"
    print(f"{'Среднее':<8} | {avg_b1:<9.4f} | {avg_b2:<9.4f} | {avg_b3:<7.4f} | {avg_cell:<14} | {avg_mase:.2f}")
    print("-" * 70)
    print(f"Итог: WAPE {avg_model:.4f} vs лучший baseline {best_base:.4f} (-{(1 - avg_model / best_base):.1%}), MASE < 1 у {avg_under1:.1%} SKU")

    # 2 - финальное обучение на всей истории для kaggle
    full_train_cutoffs = [m for m in month_cols if month_cols.index(m) >= 12 and month_cols.index(m) <= len(month_cols) - 4]  # все доступные срезы до конца
    target_test_months = ['2021-12', '2022-01', '2022-02']  # три зимних месяца для прогноза

    final_forecaster = EnsembleDemandForecaster(random_state=RANDOM_SEED)  # чистая модель для финала
    final_forecaster.fit(train_df, full_train_cutoffs, eval_sku.split_history)  # обучаю на всей истории
    sub_df = final_forecaster.predict(train_df, target_test_months)  # считаю итоговые прогнозы

    # выравниваю порядок строк строго по образцу sample_submission.csv
    sample_sub_path = os.path.join(base_dir, 'data', 'sample_submission.csv')  # путь к файлу-образцу
    if os.path.exists(sample_sub_path):  # если образец есть на диске
        sample_sub = pd.read_csv(sample_sub_path)  # читаю нужный список id
        sub_df = sample_sub[['id']].merge(sub_df, on='id', how='left')  # приклеиваю прогнозы по порядку id

    sub_df.to_csv(sub_path, index=False)  # сохраняю готовый файл без номеров строк
    elapsed = time.time() - start_time  # общее время работы в секундах

    print(f"\nПрогноз {target_test_months[0]}..{target_test_months[-1]} -> {sub_path}")
    print(f"Строк: {len(sub_df):,} | NaN: {sub_df['prediction'].isna().sum()} | <0: {(sub_df['prediction'] < 0).sum()} | Время: {elapsed:.2f} сек")


if __name__ == '__main__':  # срабатывает при прямом запуске файла
    main()  # запускаю главную функцию
