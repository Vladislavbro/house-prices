import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PROJ_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJ_ROOT / "data" / "raw"
RUNS_DIR = PROJ_ROOT / "runs"

SEED = 42
ID_COL = "Id"
TARGET_COL = "SalePrice"
OUTLIER_IDS = [524, 1299]

QUALITY_SCALE = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
EXPOSURE_SCALE = ["None", "No", "Mn", "Av", "Gd"]
BSMT_FIN_SCALE = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
GARAGE_FIN_SCALE = ["None", "Unf", "RFn", "Fin"]
FUNCTIONAL_SCALE = ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"]
FENCE_SCALE = ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"]
LOT_SHAPE_SCALE = ["IR3", "IR2", "IR1", "Reg"]
LAND_SLOPE_SCALE = ["Sev", "Mod", "Gtl"]
PAVED_DRIVE_SCALE = ["N", "P", "Y"]

NUM_ZERO_FILL_COLS = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
    "GarageYrBlt",
]

CAT_NONE_FILL_COLS = [
    "Alley",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MasVnrType",
]

FORCE_CAT_COLS = ["MSSubClass"]

ORDINAL_MAPPINGS: dict[str, list[str]] = {
    "ExterQual": QUALITY_SCALE,
    "ExterCond": QUALITY_SCALE,
    "BsmtQual": QUALITY_SCALE,
    "BsmtCond": QUALITY_SCALE,
    "HeatingQC": QUALITY_SCALE,
    "KitchenQual": QUALITY_SCALE,
    "FireplaceQu": QUALITY_SCALE,
    "GarageQual": QUALITY_SCALE,
    "GarageCond": QUALITY_SCALE,
    "PoolQC": QUALITY_SCALE,
    "BsmtExposure": EXPOSURE_SCALE,
    "BsmtFinType1": BSMT_FIN_SCALE,
    "BsmtFinType2": BSMT_FIN_SCALE,
    "GarageFinish": GARAGE_FIN_SCALE,
    "Functional": FUNCTIONAL_SCALE,
    "Fence": FENCE_SCALE,
    "LotShape": LOT_SHAPE_SCALE,
    "LandSlope": LAND_SLOPE_SCALE,
    "PavedDrive": PAVED_DRIVE_SCALE,
}


@dataclass(frozen=True)
class ModelSpec:
    """Хранит описание модели, типа препроцессинга и базовых гиперпараметров."""

    name: str
    kind: Literal["ridge", "lasso", "elasticnet", "huber", "catboost", "lightgbm", "nn"]
    is_linear: bool
    params: dict[str, Any] = field(default_factory=dict)
    use_eval_set: bool = False
    robust_scale: bool = False


MODELS: dict[str, ModelSpec] = {
    "ridge": ModelSpec(
        name="ridge",
        kind="ridge",
        is_linear=True,
    ),
    "lasso": ModelSpec(
        name="lasso",
        kind="lasso",
        is_linear=True,
        params={"cv": 5, "max_iter": 10000},
    ),
    "elasticnet": ModelSpec(
        name="elasticnet",
        kind="elasticnet",
        is_linear=True,
        params={"l1_ratio": [0.1, 0.5, 0.7, 0.9, 0.95, 1.0], "cv": 5, "max_iter": 10000},
    ),
    "huber": ModelSpec(
        name="huber",
        kind="huber",
        is_linear=True,
        params={"alpha": 10.0, "epsilon": 1.35, "max_iter": 2000},
        robust_scale=False,
    ),
    "catboost": ModelSpec(
        name="catboost",
        kind="catboost",
        is_linear=False,
        params={
            "iterations": 3000,
            "learning_rate": 0.03,
            "depth": 5,
            "l2_leaf_reg": 5.0,
            "early_stopping_rounds": 100,
            "verbose": 0,
        },
        use_eval_set=True,
    ),
    "lightgbm": ModelSpec(
        name="lightgbm",
        kind="lightgbm",
        is_linear=False,
        params={
            "n_estimators": 3000,
            "learning_rate": 0.02,
            "num_leaves": 15,
            "colsample_bytree": 0.7,
            "subsample": 0.8,
            "subsample_freq": 1,
            "min_child_samples": 15,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
        },
        use_eval_set=True,
    ),
    "nn": ModelSpec(
        name="nn",
        kind="nn",
        is_linear=False,
        params={
            "hidden_dims": [128, 64],
            "dropout": 0.2,
            "lr": 3e-3,
            "weight_decay": 1e-3,
            "epochs": 250,
            "batch_size": 64,
            "patience": 25,
        },
        use_eval_set=True,
    ),
}

BENCH_MODELS = ["ridge", "lightgbm", "catboost"]


def get_model_spec(model_name: str) -> ModelSpec:
    """Возвращает спецификацию модели по имени."""
    if model_name not in MODELS:
        available = ", ".join(sorted(MODELS))
        raise KeyError(f"Неизвестная модель '{model_name}'. Доступны: {available}")
    return MODELS[model_name]


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Преобразует CLI-строки формата key=value в словарь гиперпараметров."""
    parsed: dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Ожидается формат key=value, получено: {item}")
        key, raw_val = item.split("=", 1)
        try:
            parsed[key] = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            parsed[key] = raw_val
    return parsed
