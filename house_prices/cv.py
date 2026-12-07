from collections.abc import Iterator
from dataclasses import dataclass
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, StratifiedKFold

from house_prices.models import (
    build_model,
    extract_feature_importance,
    fit_model,
    predict_model,
)
from house_prices.preprocessing import build_preprocessor
from house_prices.settings import CVConfig, ExperimentConfig


class QuantileStratifiedKFold:
    """Разбивает регрессионный таргет на фолды со стратификацией по квантильным бинам."""

    def __init__(
        self, n_splits: int = 5, n_bins: int = 10, shuffle: bool = True, random_state: int = 42
    ) -> None:
        self.n_splits = n_splits
        self.n_bins = n_bins
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self, X: pd.DataFrame, y: pd.Series | np.ndarray
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Генерирует пары индексов train и val с учётом распределения таргета."""
        bins = pd.qcut(y, q=self.n_bins, labels=False, duplicates="drop")
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state if self.shuffle else None,
        )
        return skf.split(X, bins)


def build_splitter(
    cv_cfg: CVConfig, seed: int
) -> KFold | StratifiedKFold | QuantileStratifiedKFold:
    """Создаёт сплиттер кросс-валидации по конфигу."""
    rs = seed if cv_cfg.shuffle else None
    if cv_cfg.strategy == "stratified_regression":
        return QuantileStratifiedKFold(
            n_splits=cv_cfg.n_splits,
            n_bins=cv_cfg.n_bins,
            shuffle=cv_cfg.shuffle,
            random_state=seed,
        )
    if cv_cfg.strategy == "stratified":
        return StratifiedKFold(n_splits=cv_cfg.n_splits, shuffle=cv_cfg.shuffle, random_state=rs)
    return KFold(n_splits=cv_cfg.n_splits, shuffle=cv_cfg.shuffle, random_state=rs)


def transform_target(y: np.ndarray, target_transform: str) -> np.ndarray:
    """Преобразует таргет перед обучением."""
    if target_transform == "log1p":
        return np.log1p(y)
    return y


def inverse_transform_target(y: np.ndarray, target_transform: str) -> np.ndarray:
    """Возвращает предсказания в исходный масштаб таргета."""
    if target_transform == "log1p":
        return np.clip(np.expm1(y), 0.0, None)
    return y


def is_higher_better(metric: str) -> bool:
    """Сообщает, соответствует ли большее значение метрики лучшему качеству."""
    return metric in {"roc_auc", "accuracy"}


def compute_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    """Вычисляет целевую метрику качества."""
    if metric == "rmsle":
        return float(root_mean_squared_log_error(y_true, np.clip(y_pred, 0.0, None)))
    if metric == "rmse":
        return float(root_mean_squared_error(y_true, y_pred))
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    if metric == "roc_auc":
        return float(roc_auc_score(y_true, y_pred))
    if metric == "accuracy":
        return float(accuracy_score(y_true, (y_pred >= 0.5).astype(int)))
    raise ValueError(f"Неизвестная метрика: {metric}")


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
    cfg: ExperimentConfig,
) -> CVResult:
    """Выполняет кросс-валидацию с препроцессингом внутри фолдов и усредняет test-прогнозы."""
    started = time.perf_counter()
    splitter = build_splitter(cfg.cv, cfg.seed)
    y_raw = y.to_numpy(dtype=float)
    y_trans = transform_target(y_raw, cfg.data.target_transform)

    oof_raw = np.zeros(len(X), dtype=float)
    test_fold_preds: list[np.ndarray] = []
    fold_scores: list[float] = []
    importances: dict[str, pd.Series] = {}

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X, y_raw)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y_trans[train_idx], y_trans[val_idx]

        preprocessor = build_preprocessor(
            X_tr, cfg.data, cfg.model.preprocessing, cfg.model.kind, cfg.seed
        )
        X_tr_t = preprocessor.fit_transform(X_tr, y_tr)
        X_val_t = preprocessor.transform(X_val)
        X_test_t = preprocessor.transform(X_test)

        model = build_model(cfg.model, cfg.data.task, cfg.seed + fold_idx)
        fit_model(model, cfg.model, X_tr_t, y_tr, X_val_t, y_val)

        val_pred_t = predict_model(model, X_val_t, cfg.data.task)
        val_pred = inverse_transform_target(val_pred_t, cfg.data.target_transform)
        oof_raw[val_idx] = val_pred
        fold_scores.append(compute_metric(y_raw[val_idx], val_pred, cfg.cv.metric))

        test_fold_preds.append(predict_model(model, X_test_t, cfg.data.task))

        imp = extract_feature_importance(model, list(X_tr_t.columns))
        if imp is not None:
            importances[f"fold_{fold_idx}"] = imp

    test_pred_t = np.mean(test_fold_preds, axis=0)
    test_preds = inverse_transform_target(test_pred_t, cfg.data.target_transform)

    fi_df: pd.DataFrame | None = None
    if importances:
        fold_df = pd.DataFrame(importances).fillna(0.0)
        fi_df = pd.DataFrame(
            {
                "feature": fold_df.index,
                "mean": fold_df.mean(axis=1),
                "std": fold_df.std(axis=1, ddof=0),
            }
        )
        fi_df = fi_df.sort_values("mean", ascending=False).reset_index(drop=True)

    return CVResult(
        oof=oof_raw,
        test_preds=test_preds,
        fold_scores=fold_scores,
        oof_score=compute_metric(y_raw, oof_raw, cfg.cv.metric),
        mean_score=float(np.mean(fold_scores)),
        std_score=float(np.std(fold_scores)),
        feature_importance=fi_df,
        elapsed_sec=round(time.perf_counter() - started, 2),
    )
