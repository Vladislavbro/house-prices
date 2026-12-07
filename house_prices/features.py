from pathlib import Path

import pandas as pd

from house_prices.config import (
    CAT_NONE_FILL_COLS,
    FORCE_CAT_COLS,
    ID_COL,
    NUM_ZERO_FILL_COLS,
    RAW_DIR,
    TARGET_COL,
)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Применяет доменную очистку и строит признаки."""
    out = df.copy()

    for col in CAT_NONE_FILL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("None").astype(str)

    for col in NUM_ZERO_FILL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna(0.0)

    for col in FORCE_CAT_COLS:
        if col in out.columns:
            out[col] = out[col].astype(str)

    if "Utilities" in out.columns:
        out = out.drop(columns=["Utilities"])

    if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"}.issubset(out.columns):
        out["TotalSF"] = out["TotalBsmtSF"] + out["1stFlrSF"] + out["2ndFlrSF"]

    if {"BsmtFinSF1", "BsmtFinSF2", "1stFlrSF", "2ndFlrSF"}.issubset(out.columns):
        out["TotalFinSF"] = (
            out["BsmtFinSF1"] + out["BsmtFinSF2"] + out["1stFlrSF"] + out["2ndFlrSF"]
        )

    porch_cols = ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
    if set(porch_cols).issubset(out.columns):
        out["TotalPorchSF"] = out[porch_cols].sum(axis=1)

    bath_cols = ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"]
    if set(bath_cols).issubset(out.columns):
        out["TotalBath"] = (
            out["FullBath"]
            + 0.5 * out["HalfBath"]
            + out["BsmtFullBath"]
            + 0.5 * out["BsmtHalfBath"]
        )

    if {"YrSold", "YearBuilt"}.issubset(out.columns):
        out["HouseAge"] = (out["YrSold"] - out["YearBuilt"]).clip(lower=0)
        out["IsNew"] = (out["YrSold"] == out["YearBuilt"]).astype(int)

    if {"YrSold", "YearRemodAdd", "YearBuilt"}.issubset(out.columns):
        out["RemodAge"] = (out["YrSold"] - out["YearRemodAdd"]).clip(lower=0)
        out["IsRemodeled"] = (out["YearRemodAdd"] > out["YearBuilt"]).astype(int)

    if {"GarageYrBlt", "YearBuilt", "YrSold"}.issubset(out.columns):
        garage_yr = out["GarageYrBlt"].where(out["GarageYrBlt"] > 0, out["YearBuilt"])
        out["GarageYrBlt"] = garage_yr
        out["GarageAge"] = (out["YrSold"] - garage_yr).clip(lower=0)

    if "MoSold" in out.columns:
        out["MoSold"] = out["MoSold"].astype(str)

    flag_map = {
        "HasPool": "PoolArea",
        "Has2ndFlr": "2ndFlrSF",
        "HasGarage": "GarageArea",
        "HasBsmt": "TotalBsmtSF",
        "HasFireplace": "Fireplaces",
        "HasPorch": "TotalPorchSF",
        "HasMasVnr": "MasVnrArea",
    }
    for flag_name, src_col in flag_map.items():
        if src_col in out.columns:
            out[flag_name] = (out[src_col] > 0).astype(int)

    if {"OverallQual", "OverallCond"}.issubset(out.columns):
        out["OverallGrade"] = out["OverallQual"] * out["OverallCond"]

    if {"OverallQual", "TotalSF"}.issubset(out.columns):
        out["Qual_x_TotalSF"] = out["OverallQual"] * out["TotalSF"]

    if {"OverallQual", "GrLivArea"}.issubset(out.columns):
        out["Qual_x_GrLivArea"] = out["OverallQual"] * out["GrLivArea"]

    if {"BsmtFinSF1", "BsmtFinSF2", "TotalBsmtSF"}.issubset(out.columns):
        out["BsmtFinRatio"] = (out["BsmtFinSF1"] + out["BsmtFinSF2"]) / (out["TotalBsmtSF"] + 1.0)

    if {"2ndFlrSF", "GrLivArea"}.issubset(out.columns):
        out["SecondFlrRatio"] = out["2ndFlrSF"] / (out["GrLivArea"] + 1.0)

    if {"GrLivArea", "TotRmsAbvGrd"}.issubset(out.columns):
        out["AreaPerRoom"] = out["GrLivArea"] / (out["TotRmsAbvGrd"] + 1.0)

    if {"GrLivArea", "LotArea"}.issubset(out.columns):
        out["LivAreaToLot"] = out["GrLivArea"] / (out["LotArea"] + 1.0)

    if {"GarageArea", "GarageCars"}.issubset(out.columns):
        out["GarageAreaPerCar"] = out["GarageArea"] / (out["GarageCars"] + 1.0)

    if {"TotRmsAbvGrd", "TotalBath"}.issubset(out.columns):
        out["RoomsPerBath"] = out["TotRmsAbvGrd"] / (out["TotalBath"] + 1.0)

    return out


def load_data(
    train_path: Path = RAW_DIR / "train.csv",
    test_path: Path = RAW_DIR / "test.csv",
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Загружает train и test, строит фичи и отделяет идентификаторы и таргет."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_ids = train_df.pop(ID_COL)
    test_ids = test_df.pop(ID_COL)
    y_train = train_df.pop(TARGET_COL)

    return make_features(train_df), y_train, make_features(test_df), train_ids, test_ids
