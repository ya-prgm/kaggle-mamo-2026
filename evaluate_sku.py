# оценка прогнозов - считает ошибки wape и mase по каждому товару
import numpy as np  # работа с массивами чисел
import pandas as pd  # работа с таблицами

SEASON_LENGTH = 12  # сезонность - 12 месяцев или год
HORIZON = 3  # горизонт - прогноз на 3 месяца вперед


def split_history(train: pd.DataFrame, cutoff: str) -> tuple:
    # split_history - делит таблицу на прошлое до даты cutoff и факт на 3 месяца после
    month_columns = _get_month_columns(train)  # берем все колонки с месяцами
    cutoff_position = _find_cutoff_position(month_columns, cutoff)  # находим номер колонки cutoff
    holdout_columns = month_columns[cutoff_position + 1:cutoff_position + 1 + HORIZON]  # 3 месяца после cutoff
    history = train.drop(columns=month_columns[cutoff_position + 1:])  # прошлое - оставляем все до cutoff
    melted = train.melt(id_vars='sku', value_vars=holdout_columns, var_name='month', value_name='actual')  # разворачиваем в длинный вид
    melted['id'] = melted['sku'].astype(str) + '_' + melted['month']  # id - ключ вида товар_месяц
    return history, melted[['id', 'actual']]  # отдаем историю и таблицу реальных продаж


def compute_wape(actuals: np.ndarray, predictions: np.ndarray) -> float:
    # wape - общая ошибка по модулю деленная на сумму всех реальных продаж
    denominator = np.abs(actuals).sum()  # сумма всех реальных продаж

    if denominator == 0:  # защита от деления на ноль
        raise ValueError('Сумма модулей факта равна нулю, WAPE не определён.')

    return float(np.abs(actuals - predictions).sum() / denominator)  # считаем долю ошибки


def compute_mase_per_sku(history: pd.DataFrame, evaluation: pd.DataFrame) -> pd.Series:
    # mase - ошибка модели по товару деленная на его средний годовой скачок
    values = history[_get_month_columns(history)].to_numpy(dtype=float)  # матрица продаж по месяцам
    seasonal_differences = np.abs(values[:, SEASON_LENGTH:] - values[:, :-SEASON_LENGTH])  # разница с тем же месяцем год назад
    scale = pd.Series(seasonal_differences.mean(axis=1), index=history['sku'].to_numpy())  # средний годовой скачок по товару
    scale = scale[scale > 0]  # убираем товары с нулевым движением

    errors = evaluation.assign(  # вытаскиваем номер товара sku и модуль ошибки
        sku=evaluation['id'].str.split('_').str[0].astype(int),
        error=(evaluation['actual'] - evaluation['prediction']).abs(),
    )
    mean_errors = errors.groupby('sku')['error'].mean()  # средняя ошибка модели для каждого товара
    mase = mean_errors.reindex(scale.index) / scale  # делим ошибку модели на годовой скачок
    return mase.rename('mase').rename_axis('sku')  # возвращаем mase с индексом sku


def build_evaluation(actuals: pd.DataFrame, submission: pd.DataFrame) -> pd.DataFrame:
    # build_evaluation - проверяет формат и склеивает факт с прогнозом по id
    if not {'id', 'prediction'}.issubset(submission.columns):  # проверяем нужные колонки
        raise ValueError('В файле предсказаний должны быть столбцы id и prediction.')

    if submission['id'].duplicated().any():  # проверяем что нет повторяющихся id
        raise ValueError('В столбце id файла предсказаний есть повторы.')

    if set(actuals['id']) != set(submission['id']):  # проверяем совпадение всех id
        raise ValueError('Значения id в файле предсказаний не совпадают с оцениваемыми строками.')

    evaluation = actuals[['id', 'actual']].merge(submission[['id', 'prediction']], on='id')  # соединяем факт и прогноз
    evaluation['prediction'] = pd.to_numeric(evaluation['prediction'], errors='coerce')  # переводим прогнозы в числа

    if not np.isfinite(evaluation['prediction'].to_numpy(dtype=float)).all():  # проверяем что нет пропусков и бесконечности
        raise ValueError('Столбец prediction должен содержать только конечные числа.')

    return evaluation  # возвращаем готовую таблицу сверки


def _find_cutoff_position(month_columns: list, cutoff: str) -> int:
    # cutoff - последняя дата истории, тут проверяем что до и после нее хватает месяцев
    if cutoff not in month_columns:  # если такого месяца нет в таблице
        raise ValueError(f'Месяц {cutoff} не найден в train.csv.')

    cutoff_position = month_columns.index(cutoff)  # индекс месяца cutoff в списке

    if len(month_columns) - cutoff_position - 1 < HORIZON:  # хватает ли 3 месяцев впереди
        raise ValueError(f'После {cutoff} в train.csv меньше {HORIZON} месяцев для факта.')

    if cutoff_position + 1 < SEASON_LENGTH + 1:  # хватает ли 13 месяцев до cutoff
        raise ValueError(f'До {cutoff} включительно меньше {SEASON_LENGTH + 1} месяцев истории для масштаба MASE.')

    return cutoff_position  # возвращаем номер колонки среза


def _get_month_columns(table: pd.DataFrame) -> list:
    # выбираем все колонки с датами - их имена начинаются на 20
    return [column for column in table.columns if column[:2] == '20']
