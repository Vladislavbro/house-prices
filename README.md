# House Prices (Kaggle)

ML/DL-пайплайн для [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

## Что сделано

- **Валидация:** квантильно-стратифицированный K-Fold (5–15 фолдов), отсев выбросов только в train, OOF-оценка на всех 1460 домах.
- **Признаки:** общие площади, возраст дома и ремонта, «качество × площадь», флаги удобств, районные статистики.
- **Модели:** линейные (`Ridge`, `Lasso`, `ElasticNet`, `Huber`), бустинги (`CatBoost`, `LightGBM`), нейросеть (`PyTorch` с эмбеддингами категорий) и `TabPFN`.
- **Ансамбль:** `CatBoost` на полных данных + линейные модели без выбросов, в финале — бленд 50/50 с `TabPFN`.
- **Учёт запусков:** артефакты прогонов в `runs/<run_id>/` и сводная таблица в `runs/experiments.csv`.

## Результаты

| Этап | OOF RMSLE (все 1460) | Public LB |
| :--- | :---: | :---: |
| Бейзлайн `Ridge` (без FE) | `0.13888` | — |
| Одиночный `CatBoost` | — | `0.12441` |
| Бленд без FE (`Lasso` + `LGBM` + `CatBoost`) | `0.12043` | `0.12076` |
| Настроенный бленд без FE (10 фолдов) | `0.12168` | `0.12059` |
| `PyTorch` (эмбеддинги категорий, FE) | `0.12620` | — |
| FE + районные статистики (базовый бленд) | `0.11919` | `0.11923` |
| Гибридный ансамбль (`CatBoost` full + линейные без выбросов) | `0.11338` | `0.11670` |
| `TabPFN` | — | `0.11649` |
| **Финальный бленд (50/50 наш ансамбль + `TabPFN`)** | — | **`0.11262`** |

## Структура

```text
main.py                     # CLI: обучение, бенчмарк, блендинг, таблица прогонов
house_prices/
  config.py                 # Настройки, списки признаков, пресеты моделей
  features.py               # Загрузка, очистка пропусков, генерация признаков
  pipeline.py               # Препроцессинг, кросс-валидация и обучение
  nn.py                     # PyTorch-модель с эмбеддингами категорий
  runs.py                   # Сохранение прогонов и сборка ансамблей
tests/
  test_pipeline.py          # Тесты пайплайна
notebooks/
  EDA.ipynb                 # Разведочный анализ
docs/
  notes.md                  # Заметки по гипотезам и экспериментам
```

## Запуск

```bash
uv sync                                                     # установка зависимостей
uv run main.py list-models                                  # доступные модели
uv run main.py train ridge                                  # обучить одну модель
uv run main.py train catboost --name cb_1 --drop-outliers   # с фильтрацией выбросов
uv run main.py train catboost depth=4 l2_leaf_reg=10        # свои гиперпараметры
uv run main.py bench --name v1 --drop-outliers              # Ridge + LightGBM + CatBoost + бленд
uv run main.py blend run_1 run_2 run_3 --method weighted    # ансамбль (mean | weighted | stack)
uv run main.py runs                                         # таблица экспериментов
```

Тесты и линтер:

```bash
uv run ruff check house_prices main.py tests/test_pipeline.py
uv run pytest tests/test_pipeline.py
```

## Стек

`scikit-learn` · `catboost` · `lightgbm` · `torch` · `scipy` · `optuna` · `shap` · `typer` · `uv` · `ruff` · `pytest`
