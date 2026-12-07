from typing import Any

from catboost import CatBoostClassifier, CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LassoCV, Ridge

from house_prices.settings import ModelConfig


def build_model(model_cfg: ModelConfig, task: str, seed: int) -> Any:
    """Создаёт экземпляр модели по конфигурации и типу задачи."""
    params = dict(model_cfg.params)
    kind = model_cfg.kind

    if kind == "ridge":
        return Ridge(**params)
    if kind == "lasso":
        params.setdefault("random_state", seed)
        return LassoCV(**params)
    if kind == "elasticnet":
        params.setdefault("random_state", seed)
        return ElasticNetCV(**params)
    if kind == "huber":
        return HuberRegressor(**params)
    if kind == "catboost":
        params.setdefault("random_seed", seed)
        cls = CatBoostClassifier if task == "binary" else CatBoostRegressor
        return cls(**params)
    if kind == "lightgbm":
        params.setdefault("random_state", seed)
        cls = lgb.LGBMClassifier if task == "binary" else lgb.LGBMRegressor
        return cls(**params)

    raise ValueError(f"Неизвестный тип модели: {kind}")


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
    model_cfg: ModelConfig,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Any:
    """Обучает модель на фолде с опциональной валидацией для early stopping."""
    if model_cfg.kind == "catboost":
        cat_cols = _cat_feature_columns(X_tr)
        fit_kwargs: dict[str, Any] = {}
        if cat_cols:
            fit_kwargs["cat_features"] = cat_cols
        if model_cfg.use_eval_set:
            fit_kwargs["eval_set"] = (X_val, y_val)
            fit_kwargs["use_best_model"] = True
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model

    if model_cfg.kind == "lightgbm":
        fit_kwargs = {}
        if model_cfg.use_eval_set:
            fit_kwargs["eval_X"] = X_val
            fit_kwargs["eval_y"] = y_val
            fit_kwargs["callbacks"] = [lgb.early_stopping(100, verbose=False)]
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model

    model.fit(X_tr, y_tr)
    return model


def predict_model(model: Any, X: pd.DataFrame, task: str) -> np.ndarray:
    """Возвращает предсказания модели для регрессии или бинарной классификации."""
    if task == "binary":
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def extract_feature_importance(model: Any, feature_names: list[str]) -> pd.Series | None:
    """Извлекает важность признаков из обученной модели."""
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        return pd.Series(values, index=feature_names)
    if hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
        return pd.Series(values, index=feature_names)
    return None
