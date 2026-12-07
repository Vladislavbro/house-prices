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
