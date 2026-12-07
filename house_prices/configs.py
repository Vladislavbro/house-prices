from house_prices.settings import (
    CVConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    PreprocessingConfig,
    apply_overrides,
    settings,
)

QUALITY_SCALE = ["None", "Po", "Fa", "TA", "Gd", "Ex"]
EXPOSURE_SCALE = ["None", "No", "Mn", "Av", "Gd"]
BSMT_FIN_SCALE = ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
GARAGE_FIN_SCALE = ["None", "Unf", "RFn", "Fin"]
FUNCTIONAL_SCALE = ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"]
FENCE_SCALE = ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"]
LOT_SHAPE_SCALE = ["IR3", "IR2", "IR1", "Reg"]
LAND_SLOPE_SCALE = ["Sev", "Mod", "Gtl"]
PAVED_DRIVE_SCALE = ["N", "P", "Y"]

HOUSE_PRICES_DATA = DataConfig(
    train_path=settings.raw_data_dir / "train.csv",
    test_path=settings.raw_data_dir / "test.csv",
    id_col="Id",
    target_col="SalePrice",
    task="regression",
    target_transform="log1p",
    drop_indices=[],
    drop_cols=[],
    num_zero_fill_cols=[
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
    ],
    cat_none_fill_cols=[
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
    ],
    ordinal_mappings={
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
    },
    force_cat_cols=["MSSubClass"],
)

LINEAR_PREP = PreprocessingConfig(
    preset="linear",
    num_impute="median",
    cat_impute="most_frequent",
    cat_encoding="onehot",
    scale_num=True,
    skew_threshold=0.75,
)

TREE_PREP = PreprocessingConfig(
    preset="tree",
    num_impute="median",
    cat_impute="constant",
    cat_encoding="native",
    scale_num=False,
    skew_threshold=None,
)

MODELS: dict[str, ModelConfig] = {
    "ridge": ModelConfig(
        name="ridge",
        kind="ridge",
        preprocessing=LINEAR_PREP,
        params={"alpha": 10.0},
    ),
    "lasso": ModelConfig(
        name="lasso",
        kind="lasso",
        preprocessing=LINEAR_PREP,
        params={"cv": 5, "max_iter": 10000},
    ),
    "elasticnet": ModelConfig(
        name="elasticnet",
        kind="elasticnet",
        preprocessing=LINEAR_PREP,
        params={"l1_ratio": [0.1, 0.5, 0.7, 0.9, 0.95, 1.0], "cv": 5, "max_iter": 10000},
    ),
    "huber": ModelConfig(
        name="huber",
        kind="huber",
        preprocessing=LINEAR_PREP,
        params={"alpha": 1.0, "epsilon": 1.35, "max_iter": 2000},
    ),
    "catboost": ModelConfig(
        name="catboost",
        kind="catboost",
        preprocessing=TREE_PREP,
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
    "lightgbm": ModelConfig(
        name="lightgbm",
        kind="lightgbm",
        preprocessing=TREE_PREP,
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
}


def build_experiment(
    model_name: str, overrides: list[str] | None = None
) -> ExperimentConfig:
    """Собирает конфигурацию эксперимента по имени модели и CLI-оверрайдам."""
    if model_name not in MODELS:
        available = ", ".join(sorted(MODELS))
        raise KeyError(f"Неизвестная модель '{model_name}'. Доступны: {available}")

    cfg = ExperimentConfig(
        seed=settings.seed,
        data=HOUSE_PRICES_DATA.model_copy(deep=True),
        cv=CVConfig(),
        model=MODELS[model_name].model_copy(deep=True),
    )
    return apply_overrides(cfg, overrides or [])
