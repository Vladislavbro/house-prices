import pandas as pd

from house_prices.settings import DataConfig


def make_features(df: pd.DataFrame, data_cfg: DataConfig) -> pd.DataFrame:
    """Применяет доменную очистку и строит статичные признаки."""
    out = df.copy()

    for col in data_cfg.cat_none_fill_cols:
        if col in out.columns:
            out[col] = out[col].fillna("None").astype(str)

    for col in data_cfg.num_zero_fill_cols:
        if col in out.columns:
            out[col] = out[col].fillna(0.0)

    for col in data_cfg.force_cat_cols:
        if col in out.columns:
            out[col] = out[col].astype(str)

    drop_cols = [col for col in data_cfg.drop_cols if col in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    return out
