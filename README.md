# house-prices

Пайплайн для решения табличных задач (Kaggle House Prices): конфиги на Pydantic, препроцессинг без утечек внутри фолдов, квантильно-стратифицированный CV и ансамблирование по OOF.

## Стек

- **Окружение и качество кода:** `uv`, `ruff`, `pytest`
- **Конфиги и CLI:** `pydantic`, `pydantic-settings`, `typer`
- **ML:** `scikit-learn`, `catboost`, `lightgbm`, `scipy`, `optuna`, `shap`

## Структура

```text
main.py                     # Typer CLI: train / blend / list-models / runs
house_prices/
  settings.py               # BaseSettings и Pydantic-схемы конфигов + CLI-оверрайды
  configs.py                # Конфиг датасета и пресеты моделей (меняется под задачу)
  features.py               # Доменная очистка и фичи (меняется под задачу)
  preprocessing.py          # ColumnTransformer (num / ord / nom) + SkewLog + native categories
  cv.py                     # QuantileStratifiedKFold, CV-цикл, метрики, target transform
  models.py                 # Фабрика моделей, eval_set / early stopping, feature importance
  artifacts.py              # Загрузка данных и сохранение артефактов прогона в runs/
  ensembles.py              # Ансамбли (mean / weighted / stack) поверх сохранённых OOF
tests/
  test_pipeline.py          # Юнит-тесты пайплайна
```

## Использование

```bash
uv sync                                       # установить окружение
uv run main.py list-models                    # список доступных пресетов моделей
uv run main.py train ridge                    # базовый прогон
uv run main.py train catboost --name cb_base  # прогон с кастомным именем в runs/
```

Переопределение параметров через `-p key=value` (короткие имена попадают в `model.params`, с точкой — в любой раздел конфига):

```bash
uv run main.py train catboost -p depth=4 -p l2_leaf_reg=10 -p data.drop_indices="[523, 1298]"
uv run main.py train lightgbm -p learning_rate=0.03 -p cv.n_splits=10
```

Ансамблирование и просмотр результатов:

```bash
uv run main.py blend run_1 run_2 run_3 --method weighted   # mean | weighted | stack
uv run main.py runs                                        # таблица всех прогонов из runs/experiments.csv
```

Каждый прогон сохраняется в `runs/<run_id>/` (`config.json`, `metrics.json`, `oof.csv`, `test_pred.csv`, `submission.csv`, `feature_importance.csv`), а сводка дописывается в `runs/experiments.csv`.

## Проверки

```bash
uv run ruff check house_prices main.py tests/test_pipeline.py
uv run pytest tests/test_pipeline.py
```
