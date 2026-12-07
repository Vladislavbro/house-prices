from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, RidgeCV

from house_prices.artifacts import append_experiment_log, make_run_id
from house_prices.cv import (
    build_splitter,
    compute_metric,
    inverse_transform_target,
    is_higher_better,
    transform_target,
)
from house_prices.settings import ExperimentConfig


@dataclass
class EnsembleResult:
    """Хранит результаты ансамблирования, веса и путь к артефактам."""

    method: str
    oof_score: float
    weights: dict[str, float]
    out_dir: Path


def _load_run_configs(runs_dir: Path, run_ids: list[str]) -> list[ExperimentConfig]:
    """Читает конфиги всех выбранных для ансамбля прогонов."""
    configs: list[ExperimentConfig] = []
    for run_id in run_ids:
        cfg_path = runs_dir / run_id / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Не найден конфиг прогона: {cfg_path}")
        configs.append(ExperimentConfig.model_validate_json(cfg_path.read_text(encoding="utf-8")))
    return configs


def _load_aligned_predictions(
    runs_dir: Path, run_ids: list[str], id_col: str
) -> tuple[pd.Index, np.ndarray, np.ndarray, pd.Index, np.ndarray]:
    """Загружает и выравнивает по id OOF- и test-предсказания прогонов."""
    oof_frames = {
        run_id: pd.read_csv(runs_dir / run_id / "oof.csv", index_col=id_col) for run_id in run_ids
    }
    oof_df = pd.DataFrame({run_id: frame["pred"] for run_id, frame in oof_frames.items()})
    first_oof = next(iter(oof_frames.values())).loc[oof_df.index]
    y_true = first_oof["target"].to_numpy(dtype=float)

    test_frames = {
        run_id: pd.read_csv(runs_dir / run_id / "test_pred.csv", index_col=id_col)["pred"]
        for run_id in run_ids
    }
    test_df = pd.DataFrame(test_frames)
    return (
        oof_df.index,
        oof_df.to_numpy(dtype=float),
        y_true,
        test_df.index,
        test_df.to_numpy(dtype=float),
    )


def _optimize_weights(
    oof_t: np.ndarray, y_raw: np.ndarray, target_transform: str, metric: str
) -> np.ndarray:
    """Подбирает неотрицательные веса моделей, оптимизируя метрику на OOF."""
    n_models = oof_t.shape[1]
    sign = -1.0 if is_higher_better(metric) else 1.0

    def loss(weights: np.ndarray) -> float:
        blended = inverse_transform_target(oof_t @ weights, target_transform)
        return sign * compute_metric(y_raw, blended, metric)

    result = minimize(
        loss,
        x0=np.full(n_models, 1.0 / n_models),
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    return np.asarray(result.x, dtype=float)


def _stack_predictions(
    oof_t: np.ndarray,
    y_raw: np.ndarray,
    test_t: np.ndarray,
    base_cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Обучает мета-модель по фолдам на OOF-предсказаниях."""
    splitter = build_splitter(base_cfg.cv, base_cfg.seed)
    y_t = transform_target(y_raw, base_cfg.data.target_transform)
    meta_oof = np.zeros(len(y_raw), dtype=float)
    meta_test_folds: list[np.ndarray] = []

    X_oof = pd.DataFrame(oof_t)
    for train_idx, val_idx in splitter.split(X_oof, y_raw):
        if base_cfg.data.task == "binary":
            meta = LogisticRegression(C=1.0, max_iter=1000)
            meta.fit(oof_t[train_idx], y_raw[train_idx])
            meta_oof[val_idx] = meta.predict_proba(oof_t[val_idx])[:, 1]
            meta_test_folds.append(meta.predict_proba(test_t)[:, 1])
        else:
            meta = RidgeCV(alphas=np.logspace(-3, 3, 25))
            meta.fit(oof_t[train_idx], y_t[train_idx])
            meta_oof[val_idx] = meta.predict(oof_t[val_idx])
            meta_test_folds.append(meta.predict(test_t))

    full_meta = (
        LogisticRegression(C=1.0, max_iter=1000).fit(oof_t, y_raw)
        if base_cfg.data.task == "binary"
        else RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(oof_t, y_t)
    )
    coefs = np.asarray(full_meta.coef_, dtype=float).ravel()
    return meta_oof, np.mean(meta_test_folds, axis=0), coefs


def run_ensemble(
    runs_dir: Path,
    run_ids: list[str],
    method: Literal["mean", "weighted", "stack"] = "weighted",
    run_name: str | None = None,
) -> EnsembleResult:
    """Строит ансамбль из сохранённых прогонов и сохраняет сабмит и метрики."""
    if len(run_ids) < 2:
        raise ValueError("Для ансамбля нужно минимум 2 прогона")

    configs = _load_run_configs(runs_dir, run_ids)
    base_cfg = configs[0]
    id_col = base_cfg.data.id_col
    target_col = base_cfg.data.target_col
    transform = base_cfg.data.target_transform
    metric = base_cfg.cv.metric

    train_ids, oof_raw, y_raw, test_ids, test_raw = _load_aligned_predictions(
        runs_dir, run_ids, id_col
    )
    oof_t = transform_target(oof_raw, transform)
    test_t = transform_target(test_raw, transform)

    if method == "mean":
        weights = np.full(len(run_ids), 1.0 / len(run_ids))
        blend_oof_t = oof_t @ weights
        blend_test_t = test_t @ weights
    elif method == "weighted":
        weights = _optimize_weights(oof_t, y_raw, transform, metric)
        blend_oof_t = oof_t @ weights
        blend_test_t = test_t @ weights
    else:
        blend_oof_t, blend_test_t, weights = _stack_predictions(oof_t, y_raw, test_t, base_cfg)

    blend_oof = inverse_transform_target(blend_oof_t, transform)
    blend_test = inverse_transform_target(blend_test_t, transform)
    oof_score = compute_metric(y_raw, blend_oof, metric)
    weight_map = {run_id: round(float(w), 4) for run_id, w in zip(run_ids, weights, strict=True)}

    out_id = make_run_id(f"ensemble_{method}", run_name)
    out_dir = runs_dir / out_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": out_id,
        "method": method,
        "metric": metric,
        "oof_score": oof_score,
        "source_runs": run_ids,
        "weights": weight_map,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame({id_col: train_ids, "target": y_raw, "pred": blend_oof}).to_csv(
        out_dir / "oof.csv", index=False
    )
    pd.DataFrame({id_col: test_ids, "pred": blend_test}).to_csv(
        out_dir / "test_pred.csv", index=False
    )

    sub_pred = (blend_test >= 0.5).astype(int) if base_cfg.data.task == "binary" else blend_test
    pd.DataFrame({id_col: test_ids, target_col: sub_pred}).to_csv(
        out_dir / "submission.csv", index=False
    )

    append_experiment_log(
        runs_dir,
        {
            "run_id": out_id,
            "model": f"ensemble_{method}",
            "metric": metric,
            "cv_mean": round(oof_score, 6),
            "cv_std": 0.0,
            "oof_score": round(oof_score, 6),
            "elapsed_sec": 0.0,
            "overrides": ",".join(run_ids),
        },
    )

    return EnsembleResult(method=method, oof_score=oof_score, weights=weight_map, out_dir=out_dir)
