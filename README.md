# Прогноз продаж на зиму 2021/22

Итоговый проект по МАМО (ТюмГУ, 2026).  
Ярослав Литвинов, группа ПИ-24.03.

Задача - предсказать продажи 1 656 товаров по месяцам на декабрь 2021, январь и февраль 2022 года. На входе история за 35 месяцев (с 2019-01 по 2021-11). На выходе нужен файл `submission.csv` на 4 968 строк.

Все этапы я вынес в папку `notebooks/`, а полный разбор положил в [REPORT.md](REPORT.md):
- [1_eda.ipynb](notebooks/1_eda.ipynb) - разбор данных, единицы измерения, нули, возвраты и Парето;
- [2_baselines.ipynb](notebooks/2_baselines.ipynb) - проверка на 4 сезонах и 3 простых прогноза;
- [3_features.ipynb](notebooks/3_features.ipynb) - 48 признаков, сезонность по товару и рабочие дни РФ;
- [4_models.ipynb](notebooks/4_models.ipynb) - сравнение Ridge, Random Forest и вариантов LightGBM;
- [5_final.ipynb](notebooks/5_final.ipynb) - итоговый ансамбль, примеры по товарам и сохранение `submission.csv`.

## Что лежит в репозитории

```text
├── notebooks/
│   ├── 1_eda.ipynb            # разбор данных
│   ├── 2_baselines.ipynb      # 4 сезона и бейзлайны
│   ├── 3_features.ipynb       # признаки и календарь РФ
│   ├── 4_models.ipynb         # сравнение моделей
│   └── 5_final.ipynb          # финал и submission.csv
├── src/
│   ├── baselines.py           # 3 простые модели
│   ├── features.py            # генератор признаков
│   ├── metrics.py             # WAPE и MASE
│   └── models.py              # ансамбль LightGBM
├── evaluate_sku.py            # скрипт проверки от преподавателя
├── main.py                    # запуск всего цикла из консоли
├── requirements.txt           # библиотеки
├── REPORT.md                  # отчет по проекту
└── submission.csv             # итоговый прогноз (4 968 строк)
```

## Как запустить

1. Склонировать репозиторий и создать папку `data`:
```bash
git clone https://github.com/ya-prgm/kaggle-mamo-2026.git
cd kaggle-mamo-2026
mkdir data
```

2. Закинуть в `data/` файлы соревнования: `train.csv`, `test.csv` и `sample_submission.csv` (сами данные в Git нельзя выкладывать по правилам курса).

3. Поднять окружение и поставить пакеты:

Linux / macOS:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

4. Запустить расчет (на обычном процессоре идет около 1-1.5 минуты):
```bash
python main.py
```
Можно и через Jupyter - открыть `notebooks/5_final.ipynb` и нажать "Run All". В обоих случаях стоит `RANDOM_SEED = 42`, так что на выходе получится один и тот же `submission.csv` на 4 968 строк.

## Результаты на 4 сезонах

| Сезон | Год назад | Посл. месяц | Среднее за год | Ансамбль (WAPE) | Медиана MASE | SKU с MASE < 1 |
|---|---:|---:|---:|---:|---:|---:|
| Зима (2020-11) | 32.07% | 35.82% | 55.47% | **23.94%** | 0.535 | 80.8% |
| Весна (2021-02) | 38.77% | 45.44% | 35.38% | **31.21%** | 0.845 | 58.5% |
| Лето (2021-05) | 43.48% | 28.92% | 32.25% | **28.04%** | 0.850 | 58.4% |
| Осень (2021-08) | 31.11% | 38.04% | 27.53% | **20.97%** | 0.633 | 73.4% |
| **Среднее** | **36.36%** | **37.06%** | **37.66%** | **26.04%** | **0.716** | **67.8%** |

Репозиторий открыт для проверки преподавателю (`DanilZittser`).
