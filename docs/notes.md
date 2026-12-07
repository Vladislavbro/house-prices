### Notes
Ориентиры по RMSLE:
- 0.14 – 0.15 — сырой бейзлайн
- 0.125 – 0.135 — хорошая одиночная модель
- 0.115 – 0.122 — сильное решение / ансамбль

Находки из EDA:
- `SalePrice` скошен вправо → учимся на `log1p`, обратно `expm1`
- Точная коллинеарность (огромный VIF): `GrLivArea = 1st + 2nd + LowQual`, `TotalBsmtSF = BsmtFin1 + BsmtFin2 + BsmtUnf`
- Много сильных пар среди категорий (Cramér's V > 0.3) и `YearBuilt` (VIF ~6)
- `LinearRegression` взрывает веса на почти константных категориях (`Utilities`, `PoolQC`) → прогнозы в трлн / $2
- Кандидаты в выбросы: `1298`, `523` (огромная площадь при низкой цене)

Пропуски (по `data_description.txt`):
- Категории -> заполнять `"None"` (структурный `NA` = нет объекта): `Alley`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `PoolQC`, `Fence`, `MiscFeature`, а также `MasVnrType` (`pandas` читает строку `"None"` как `NaN`)
- Числовые -> заполнять `0` (нет подвала / гаража / облицовки): `MasVnrArea`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `BsmtFullBath`, `BsmtHalfBath`, `GarageCars`, `GarageArea`, `GarageYrBlt`
- Реальные пропуски (импутация медианой/модой или по группе): `LotFrontage` (числовой, медиана), `Electrical`, `MSZoning`, `Utilities`, `Functional`, `Exterior1st`, `Exterior2nd`, `KitchenQual`, `SaleType` (категориальные, как угодно)

### Results
| Эксперимент | CV mean ± std | OOF RMSLE | LB | Заметка |
| :--- | :--- | :--- | :--- | :--- |
| `LinReg` baseline (median + most_freq + TE) | `0.4703 ± 0.3786` | `0.6037` | — | взрыв весов (`197`, `810`, `1182`); без них фолды ~0.13 |
| `Ridge()` (без cat scaler) | `0.1470 ± 0.0383` | `0.1519` | — | взрывы ушли, в топе ошибок только `1298`, `523` |
| `RidgeCV` (без cat scaler) | `0.1465 ± 0.0386` | `0.1515` | — | подбор `alpha` |
| `Ridge()` (+ cat scaler) | `0.3181 ± 0.2859` | `0.4277` | — | scaler делит на ~0 у почти константных TE-фичей |
| `LassoCV` (+ cat scaler) | `0.1468 ± 0.0361` | `0.1511` | — | дефолтный `alpha=1` зануляет всё (`0.3996`) |
| `ElasticNetCV` (+ cat scaler) | `0.1465 ± 0.0363` | `0.1510` | — | лучший из линейных на полном train |
| `Ridge()` + drop(`1298`, `523`) | `0.1168 ± 0.0078` | `0.1170` | `0.13379` | std упал в 5x |
| `ElasticNetCV` + drop(`1298`, `523`) + cat scaler | `0.1160 ± 0.0075` | `0.1163` | `0.13507` | лучший CV среди линейных, но на LB чуть слабее `Ridge` |
| `LassoCV` + drop(`1298`, `523`) + `cat_imp="None"` | `0.1161 ± 0.0074` | `0.1163` | `0.13459` | на уровне `Ridge` / `ElasticNetCV` |
| `CatBoost` (log1p) + drop(`1298`, `523`) | `0.1164 ± 0.0083` | `0.1167` | `0.12441` | лучший из 5 на LB, намного устойчивее линейных на тесте |
| `Blend` (0.4 ENet + 0.2 Ridge + 0.4 CB) | `0.1119 ± 0.0079` | `0.1122` | `0.12710` | лучший OOF, но на LB линейные потянули вниз |
| `TabPFN` (ранний сабмит) | — | — | `0.11649` | ориентир на LB |

### Questions
- [ ] 

### Processed ideas

#### Good
- Переход `LinReg` → `Ridge` / `LassoCV` / `ElasticNetCV`: убрал взрыв весов, OOF упал с `0.6037` до `0.1510`
- Дроп выбросов `1298`, `523`: CV упал с `0.147` до `0.1168`, std с `0.038` до `0.0078` (проверить на LB, т.к. ушли и из val)

#### Neutral
- `StandardScaler` в `cat_pipe`: ломает `Ridge(alpha=1)` на почти константных TE-фичах, но слегка помогает `LassoCV`/`ElasticNetCV`
- `cat_imp="None"` вместо `most_frequent` (с `TargetEncoder`): почти без разницы (`0.1164` vs `0.1163`)

#### Bad
- Дефолтный `alpha=1.0` для `Lasso` / `ElasticNet` на `log1p(y)` — зануляет все веса (`0.3996`)

#### Some experimental ideas I didn't implement
- Проверить дроп почти константных колонок (`Utilities`)
- Проверить дроп дублирующих площадей (для линейных моделей)
