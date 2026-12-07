# house-prices

Компактный пайплайн для Kaggle House Prices (RMSLE): препроцессинг без утечек внутри фолдов, квантильно-стратифицированный ручной CV с фильтрацией выбросов только из train и OOF-ансамблирование.

## Стек

- **Окружение и качество кода:** `uv`, `ruff`, `pytest`
- **CLI:** `typer`
- **ML:** `scikit-learn`, `catboost`, `lightgbm`, `scipy`, `optuna`, `shap`

## Структура

```text
main.py                     # Typer CLI: train / bench / blend / list-models / runs
house_prices/
  config.py                 # Пути, списки колонок, ordinal-шкалы и пресеты моделей
  features.py               # Загрузка данных, очистка и генерация фич
  pipeline.py               # ColumnTransformer, QuantileStratifiedKFold, ручной CV и модели
  runs.py                   # Сохранение артефактов, experiments.csv и OOF-ансамбли
tests/
  test_pipeline.py          # Юнит-тесты пайплайна
```

## Использование

```bash
uv sync                                                     # установить окружение
uv run main.py list-models                                  # список доступных моделей
uv run main.py train ridge                                  # базовый прогон
uv run main.py train catboost --name cb_1 --drop-outliers   # с фильтрацией выбросов в train-фолдах
uv run main.py train catboost depth=4 l2_leaf_reg=10        # переопределение гиперпараметров
```

Быстрая проверка новых фич сразу на тройке моделей (`ridge`, `lightgbm`, `catboost`) + их `weighted`-бленд:

```bash
uv run main.py bench --name v1 --drop-outliers
```

Ансамблирование и просмотр результатов:

```bash
uv run main.py blend run_1 run_2 run_3 --method weighted    # mean | weighted | stack
uv run main.py runs                                         # таблица прогонов из runs/experiments.csv
```

Каждый прогон сохраняется в `runs/<run_id>/` (`metrics.json`, `oof.csv`, `test_pred.csv`, `submission.csv`, `feature_importance.csv`), а сводка обновляется в `runs/experiments.csv` без дублей.

## Проверки

```bash
uv run ruff check house_prices main.py tests/test_pipeline.py
uv run pytest tests/test_pipeline.py
```
