from typing import Literal, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from house_prices.settings import DataConfig, PreprocessingConfig


class SkewLogTransformer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Применяет log1p к скошенным неотрицательным числовым признакам."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Определяет список скошенных колонок на обучающем фолде."""
        df = pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        skews = df.skew(numeric_only=True)
        mins = df.min(numeric_only=True)
        self.skewed_cols_ = [
            col for col in skews.index if abs(skews[col]) > self.threshold and mins[col] >= 0
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Логарифмирует выбранные на fit числовые колонки."""
        df = pd.DataFrame(X).copy()
        for col in self.skewed_cols_:
            df[col] = np.log1p(np.clip(df[col].to_numpy(dtype=float), 0.0, None))
        return df


class CategoryDtypeTransformer(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Приводит категориальные колонки к str или единому category dtype."""

    def __init__(self, mode: Literal["str", "category"] = "category") -> None:
        self.mode = mode

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Фиксирует словарь категорий на обучающем фолде."""
        df = pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.dtypes_: dict[str, pd.CategoricalDtype] = {}
        if self.mode == "category":
            for col in df.columns:
                values = df[col].astype(str).unique().tolist()
                self.dtypes_[col] = pd.CategoricalDtype(categories=values)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Приводит колонки к целевому категориальному типу."""
        df = pd.DataFrame(X).copy()
        for col in df.columns:
            series = df[col].astype(str)
            if self.mode == "category":
                df[col] = series.astype(self.dtypes_[col])
            else:
                df[col] = series
        return df


def split_columns(
    X: pd.DataFrame, data_cfg: DataConfig
) -> tuple[list[str], list[str], list[str]]:
    """Разделяет колонки датафрейма на числовые, порядковые и номинальные."""
    ord_cols = [col for col in data_cfg.ordinal_mappings if col in X.columns]
    ord_set = set(ord_cols)
    num_cols = [
        col
        for col in X.columns
        if col not in ord_set
        and pd.api.types.is_numeric_dtype(X[col])
        and not pd.api.types.is_bool_dtype(X[col])
    ]
    num_set = set(num_cols)
    nom_cols = [col for col in X.columns if col not in ord_set and col not in num_set]
    return num_cols, ord_cols, nom_cols


def _make_num_pipeline(prep_cfg: PreprocessingConfig) -> Pipeline:
    """Собирает пайплайн обработки числовых признаков."""
    steps: list[tuple[str, BaseEstimator]] = [
        ("impute", SimpleImputer(strategy=prep_cfg.num_impute)),
    ]
    if prep_cfg.skew_threshold is not None:
        steps.append(("skew_log", SkewLogTransformer(threshold=prep_cfg.skew_threshold)))
    if prep_cfg.scale_num:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def _make_ord_pipeline(
    ord_cols: list[str], data_cfg: DataConfig, prep_cfg: PreprocessingConfig
) -> Pipeline:
    """Собирает пайплайн обработки порядковых признаков с заданным порядком."""
    categories = [data_cfg.ordinal_mappings[col] for col in ord_cols]
    steps: list[tuple[str, BaseEstimator]] = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "encode",
            OrdinalEncoder(
                categories=categories,
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ]
    if prep_cfg.scale_num:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def _make_nom_pipeline(
    prep_cfg: PreprocessingConfig, model_kind: str, seed: int
) -> Pipeline:
    """Собирает пайплайн обработки номинальных категориальных признаков."""
    if prep_cfg.cat_impute == "constant":
        imputer: BaseEstimator = SimpleImputer(strategy="constant", fill_value="Missing")
    else:
        imputer = SimpleImputer(strategy="most_frequent")

    if prep_cfg.cat_encoding == "native":
        mode: Literal["str", "category"] = "str" if model_kind == "catboost" else "category"
        encoder: BaseEstimator = CategoryDtypeTransformer(mode=mode)
    elif prep_cfg.cat_encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif prep_cfg.cat_encoding == "target":
        encoder = TargetEncoder(random_state=seed)
    else:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )

    return Pipeline([("impute", imputer), ("encode", encoder)])


def build_preprocessor(
    X: pd.DataFrame,
    data_cfg: DataConfig,
    prep_cfg: PreprocessingConfig,
    model_kind: str,
    seed: int,
) -> ColumnTransformer:
    """Собирает ColumnTransformer с сохранением pandas-выхода."""
    num_cols, ord_cols, nom_cols = split_columns(X, data_cfg)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        transformers.append(("num", _make_num_pipeline(prep_cfg), num_cols))
    if ord_cols:
        transformers.append(("ord", _make_ord_pipeline(ord_cols, data_cfg, prep_cfg), ord_cols))
    if nom_cols:
        transformers.append(("nom", _make_nom_pipeline(prep_cfg, model_kind, seed), nom_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor
