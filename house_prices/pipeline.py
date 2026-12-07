from collections.abc import Iterator
from dataclasses import dataclass
import time
from typing import Any, Literal, Self

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, RidgeCV
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import BaseCrossValidator, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from house_prices.config import ORDINAL_MAPPINGS, SEED, ModelSpec
from house_prices.nn import EntityEmbeddingRegressor


class NeighborhoodStatsTransformer(BaseEstimator, TransformerMixin):
    """Импутирует LotFrontage по району и добавляет относительные признаки к среднему по району."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> Self:
        """Запоминает районные статистики на обучающем фолде."""
        self.enabled_ = "Neighborhood" in X.columns
        if not self.enabled_:
            return self
        self.lot_medians_: dict[str, float] = {}
        self.global_lot_median_: float = 0.0
        if "LotFrontage" in X.columns:
            self.lot_medians_ = X.groupby("Neighborhood")["LotFrontage"].median().dropna().to_dict()
            self.global_lot_median_ = float(X["LotFrontage"].median())
        self.group_means_: dict[str, dict[str, float]] = {}
        self.global_means_: dict[str, float] = {}
        for col in ("TotalSF", "GrLivArea", "OverallQual"):
            if col in X.columns:
                self.group_means_[col] = X.groupby("Neighborhood")[col].mean().dropna().to_dict()
                self.global_means_[col] = float(X[col].mean())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Применяет районную импутацию и строит относительные фичи."""
        if not self.enabled_:
            return X
        out = X.copy()
        if "LotFrontage" in out.columns:
            mapped = out["Neighborhood"].map(self.lot_medians_).fillna(self.global_lot_median_)
            out["LotFrontage"] = out["LotFrontage"].fillna(mapped)
        for col in ("TotalSF", "GrLivArea"):
            if col in self.group_means_:
                mean_vals = out["Neighborhood"].map(self.group_means_[col]).fillna(self.global_means_[col])
                out[f"{col}_RelNbhd"] = out[col] / (mean_vals + 1.0)
        if "OverallQual" in self.group_means_:
            mean_vals = (
                out["Neighborhood"]
                .map(self.group_means_["OverallQual"])
                .fillna(self.global_means_["OverallQual"])
            )
            out["OverallQual_DiffNbhd"] = out["OverallQual"] - mean_vals
        return out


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
            df[col] = series.astype(self.dtypes_[col]) if self.mode == "category" else series
        return df


class QuantileStratifiedKFold(BaseCrossValidator):
    """Разбивает регрессионный таргет на фолды со стратификацией по квантильным бинам."""

    def __init__(
        self, n_splits: int = 5, n_bins: int = 10, shuffle: bool = True, random_state: int = SEED
    ) -> None:
        self.n_splits = n_splits
        self.n_bins = n_bins
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(
        self, X: Any = None, y: Any = None, groups: Any = None
    ) -> int:
        """Возвращает число фолдов кросс-валидации."""
        return self.n_splits

    def split(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Генерирует пары индексов train и val с учётом распределения таргета."""
        bins = pd.qcut(y, q=self.n_bins, labels=False, duplicates="drop")
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state if self.shuffle else None,
        )
        return skf.split(X, bins)

    def _iter_test_indices(
        self, X: Any = None, y: Any = None, groups: Any = None
    ) -> Iterator[np.ndarray]:
        """Генерирует валидационные индексы для интерфейса BaseCrossValidator."""
        for _, val_idx in self.split(X, y, groups):
            yield val_idx


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Разделяет колонки датафрейма на числовые, порядковые и номинальные."""
    ord_cols = [col for col in ORDINAL_MAPPINGS if col in X.columns]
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


def build_preprocessor(X: pd.DataFrame, spec: ModelSpec) -> ColumnTransformer:
    """Собирает ColumnTransformer с сохранением pandas-выхода."""
    num_cols, ord_cols, nom_cols = split_columns(X)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        if spec.is_linear or spec.kind == "nn":
            # PowerTransformer(yeo-johnson) убирает асимметрию (включая нули) и сразу стандартизирует;
            # RobustScaler использует медиану/IQR и устойчивее к выбросам (для Huber).
            scaler: BaseEstimator = (
                RobustScaler()
                if spec.robust_scale
                else PowerTransformer(method="yeo-johnson", standardize=True)
            )
            num_pipe = make_pipeline(SimpleImputer(strategy="median"), scaler)
        else:
            num_pipe = make_pipeline(SimpleImputer(strategy="median"))
        transformers.append(("num", num_pipe, num_cols))

    if ord_cols:
        categories = [ORDINAL_MAPPINGS[col] for col in ord_cols]
        ord_encoder = OrdinalEncoder(
            categories=categories,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
        if spec.is_linear or spec.kind == "nn":
            ord_scaler: BaseEstimator = RobustScaler() if spec.robust_scale else StandardScaler()
            ord_pipe = make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                ord_encoder,
                ord_scaler,
            )
        else:
            ord_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"), ord_encoder)
        transformers.append(("ord", ord_pipe, ord_cols))

    if nom_cols:
        if spec.is_linear:
            # min_frequency=5 схлопывает редкие категории в один бакет, защищая веса линейных моделей.
            nom_pipe = make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False),
            )
        else:
            # CatBoost принимает нативные категории как str, LightGBM — как единый pandas CategoricalDtype.
            mode: Literal["str", "category"] = "str" if spec.kind == "catboost" else "category"
            nom_pipe = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                CategoryDtypeTransformer(mode=mode),
            )
        transformers.append(("nom", nom_pipe, nom_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_model(spec: ModelSpec, params: dict[str, Any], seed: int) -> Any:
    """Создаёт экземпляр модели по спецификации и гиперпараметрам."""
    merged = {**spec.params, **params}

    if spec.kind == "ridge":
        # RidgeCV подбирает alpha через встроенный быстрый LOO-CV внутри фолда.
        merged.setdefault("alphas", np.logspace(-2, 3, 50))
        return RidgeCV(**merged)
    if spec.kind == "lasso":
        merged.setdefault("random_state", seed)
        return LassoCV(**merged)
    if spec.kind == "elasticnet":
        merged.setdefault("random_state", seed)
        return ElasticNetCV(**merged)
    if spec.kind == "huber":
        return HuberRegressor(**merged)
    if spec.kind == "catboost":
        merged.setdefault("random_seed", seed)
        return CatBoostRegressor(**merged)
    if spec.kind == "lightgbm":
        merged.setdefault("random_state", seed)
        return lgb.LGBMRegressor(**merged)
    if spec.kind == "nn":
        merged.setdefault("random_state", seed)
        return EntityEmbeddingRegressor(**merged)

    raise ValueError(f"Неизвестный тип модели: {spec.kind}")


def _cat_feature_columns(X: pd.DataFrame) -> list[str]:
    """Возвращает список нечисловых категориальных колонок датафрейма."""
    return [
        col
        for col in X.columns
        if not pd.api.types.is_numeric_dtype(X[col])
        or isinstance(X[col].dtype, pd.CategoricalDtype)
    ]


def fit_model(
    model: Any,
    spec: ModelSpec,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Any:
    """Обучает модель на фолде с опциональной валидацией для early stopping."""
    if spec.kind == "catboost":
        fit_kwargs: dict[str, Any] = {}
        cat_cols = _cat_feature_columns(X_tr)
        if cat_cols:
            fit_kwargs["cat_features"] = cat_cols
        if spec.use_eval_set:
            fit_kwargs["eval_set"] = (X_val, y_val)
            fit_kwargs["use_best_model"] = True
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model

    if spec.kind == "lightgbm":
        fit_kwargs = {}
        if spec.use_eval_set:
            fit_kwargs["eval_X"] = X_val
            fit_kwargs["eval_y"] = y_val
            fit_kwargs["callbacks"] = [lgb.early_stopping(100, verbose=False)]
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model

    if spec.kind == "nn":
        eval_set = (X_val, y_val) if spec.use_eval_set else None
        model.fit(X_tr, y_tr, eval_set=eval_set)
        return model

    model.fit(X_tr, y_tr)
    return model


def extract_feature_importance(model: Any, feature_names: list[str]) -> pd.Series | None:
    """Извлекает важность признаков из обученной модели."""
    if hasattr(model, "feature_importances_"):
        return pd.Series(np.asarray(model.feature_importances_, dtype=float), index=feature_names)
    if hasattr(model, "coef_"):
        return pd.Series(np.abs(np.asarray(model.coef_, dtype=float)).ravel(), index=feature_names)
    return None


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Вычисляет метрику RMSLE."""
    return float(root_mean_squared_log_error(y_true, np.clip(y_pred, 0.0, None)))


@dataclass
class CVResult:
    """Хранит результаты кросс-валидации и предсказания на тесте."""

    oof: np.ndarray
    test_preds: np.ndarray
    fold_scores: list[float]
    oof_score: float
    mean_score: float
    std_score: float
    feature_importance: pd.DataFrame | None
    elapsed_sec: float


def run_cv(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    train_ids: pd.Series,
    spec: ModelSpec,
    params: dict[str, Any] | None = None,
    n_splits: int = 5,
    n_bins: int = 10,
    seed: int = SEED,
    drop_ids: list[int] | None = None,
) -> CVResult:
    """Выполняет кросс-валидацию с препроцессингом и фильтрацией выбросов внутри фолдов."""
    started = time.perf_counter()
    splitter = QuantileStratifiedKFold(n_splits=n_splits, n_bins=n_bins, random_state=seed)
    y_raw = y.to_numpy(dtype=float)
    # Учим модели на log1p(y): RMSE в лог-пространстве совпадает с целевой RMSLE.
    y_log = np.log1p(y_raw)
    drop_set = set(drop_ids or [])
    id_values = train_ids.to_numpy()
    override_params = params or {}

    oof_raw = np.zeros(len(X), dtype=float)
    test_fold_preds: list[np.ndarray] = []
    fold_scores: list[float] = []
    importances: dict[str, pd.Series] = {}

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X, y_raw)):
        if drop_set:
            # Выбросы исключаем только из train_idx, чтобы val и OOF всегда оставались полными.
            keep_mask = ~np.isin(id_values[train_idx], list(drop_set))
            train_idx = train_idx[keep_mask]

        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y_log[train_idx], y_log[val_idx]

        nbhd_tf = NeighborhoodStatsTransformer().fit(X_tr, y_tr)
        X_tr_n = nbhd_tf.transform(X_tr)
        X_val_n = nbhd_tf.transform(X_val)
        X_test_n = nbhd_tf.transform(X_test)

        preprocessor = build_preprocessor(X_tr_n, spec)
        X_tr_t = preprocessor.fit_transform(X_tr_n, y_tr)
        X_val_t = preprocessor.transform(X_val_n)
        X_test_t = preprocessor.transform(X_test_n)

        model = build_model(spec, override_params, seed + fold_idx)
        fit_model(model, spec, X_tr_t, y_tr, X_val_t, y_val)

        val_pred = np.clip(np.expm1(model.predict(X_val_t)), 0.0, None)
        oof_raw[val_idx] = val_pred
        fold_scores.append(rmsle(y_raw[val_idx], val_pred))

        test_fold_preds.append(np.asarray(model.predict(X_test_t), dtype=float))

        imp = extract_feature_importance(model, list(X_tr_t.columns))
        if imp is not None:
            importances[f"fold_{fold_idx}"] = imp

    # Усреднение фолдов в log1p-пространстве соответствует геометрическому среднему цен.
    test_preds = np.clip(np.expm1(np.mean(test_fold_preds, axis=0)), 0.0, None)

    fi_df: pd.DataFrame | None = None
    if importances:
        fold_df = pd.DataFrame(importances).fillna(0.0)
        fi_df = (
            pd.DataFrame(
                {
                    "feature": fold_df.index,
                    "mean": fold_df.mean(axis=1),
                    "std": fold_df.std(axis=1, ddof=0),
                }
            )
            .sort_values("mean", ascending=False)
            .reset_index(drop=True)
        )

    return CVResult(
        oof=oof_raw,
        test_preds=test_preds,
        fold_scores=fold_scores,
        oof_score=rmsle(y_raw, oof_raw),
        mean_score=float(np.mean(fold_scores)),
        std_score=float(np.std(fold_scores)),
        feature_importance=fi_df,
        elapsed_sec=round(time.perf_counter() - started, 2),
    )
