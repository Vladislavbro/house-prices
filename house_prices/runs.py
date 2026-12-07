from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV

from house_prices.config import (
    BENCH_MODELS,
    ID_COL,
    OUTLIER_IDS,
    RUNS_DIR,
    SEED,
    TARGET_COL,
    ModelSpec,
    get_model_spec,
    parse_overrides,
)
from house_prices.features import load_data
from house_prices.pipeline import CVResult, QuantileStratifiedKFold, rmsle, run_cv


def make_run_id(model_name: str, custom_name: str | None = None) -> str:
    """Формирует идентификатор директории прогона."""
    if custom_name:
        return custom_name
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{stamp}_{model_name}"


def upsert_experiment_log(runs_dir: Path, row: dict[str, object]) -> None:
    """Обновляет или добавляет строку с итогами прогона в experiments.csv."""
    log_path = runs_dir / "experiments.csv"
    frame = pd.DataFrame([row])
    if log_path.exists():
        existing = pd.read_csv(log_path)
        existing = existing[existing["run_id"] != row["run_id"]]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(log_path, index=False)


def save_run(
    runs_dir: Path,
    spec: ModelSpec,
    params: dict[str, Any],
    result: CVResult,
    train_ids: pd.Series,
    y_train: pd.Series,
    test_ids: pd.Series,
    run_name: str | None = None,
    drop_ids: list[int] | None = None,
) -> Path:
    """Сохраняет метрики, OOF, test-прогнозы и сабмит в папку прогона."""
    run_id = make_run_id(spec.name, run_name)
    out_dir = runs_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "run_id": run_id,
        "model": spec.name,
        "cv_mean": result.mean_score,
        "cv_std": result.std_score,
        "oof_score": result.oof_score,
        "fold_scores": result.fold_scores,
        "elapsed_sec": result.elapsed_sec,
        "drop_ids": drop_ids or [],
        "params": {**spec.params, **params},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame(
        {ID_COL: train_ids.to_numpy(), "target": y_train.to_numpy(), "pred": result.oof}
    ).to_csv(out_dir / "oof.csv", index=False)

    pd.DataFrame({ID_COL: test_ids.to_numpy(), "pred": result.test_preds}).to_csv(
        out_dir / "test_pred.csv", index=False
    )

    pd.DataFrame({ID_COL: test_ids.to_numpy(), TARGET_COL: result.test_preds}).to_csv(
        out_dir / "submission.csv", index=False
    )

    if result.feature_importance is not None:
        result.feature_importance.to_csv(out_dir / "feature_importance.csv", index=False)

    notes: list[str] = []
    if drop_ids:
        notes.append(f"drop_ids={drop_ids}")
    notes.extend(f"{key}={val}" for key, val in params.items())

    upsert_experiment_log(
        runs_dir,
        {
            "run_id": run_id,
            "model": spec.name,
            "cv_mean": round(result.mean_score, 6),
            "cv_std": round(result.std_score, 6),
            "oof_score": round(result.oof_score, 6),
            "elapsed_sec": result.elapsed_sec,
            "notes": " ".join(notes),
        },
    )
    return out_dir


@dataclass
class EnsembleResult:
    """Хранит результаты ансамблирования, веса и путь к артефактам."""

    method: str
    oof_score: float
    weights: dict[str, float]
    out_dir: Path


def _load_aligned_predictions(
    runs_dir: Path, run_ids: list[str]
) -> tuple[pd.Index, np.ndarray, np.ndarray, pd.Index, np.ndarray]:
    """Загружает и проверяет совпадение идентификаторов в OOF- и test-прогнозах."""
    oof_frames = {
        run_id: pd.read_csv(runs_dir / run_id / "oof.csv", index_col=ID_COL) for run_id in run_ids
    }
    base_index = oof_frames[run_ids[0]].index
    for run_id, frame in oof_frames.items():
        if not frame.index.equals(base_index):
            raise ValueError(f"Индексы OOF в '{run_id}' не совпадают с '{run_ids[0]}'")

    oof_matrix = np.column_stack([oof_frames[r]["pred"].to_numpy(dtype=float) for r in run_ids])
    y_true = oof_frames[run_ids[0]]["target"].to_numpy(dtype=float)

    test_frames = {
        run_id: pd.read_csv(runs_dir / run_id / "test_pred.csv", index_col=ID_COL)
        for run_id in run_ids
    }
    test_index = test_frames[run_ids[0]].index
    test_matrix = np.column_stack(
        [test_frames[r].loc[test_index, "pred"].to_numpy(dtype=float) for r in run_ids]
    )
    return base_index, oof_matrix, y_true, test_index, test_matrix


def _optimize_weights(oof_log: np.ndarray, y_raw: np.ndarray) -> np.ndarray:
    """Подбирает неотрицательные веса моделей, минимизируя RMSLE на OOF."""
    n_models = oof_log.shape[1]

    def loss(weights: np.ndarray) -> float:
        return rmsle(y_raw, np.expm1(oof_log @ weights))

    # Подбираем веса на симплексе (w_i >= 0, sum(w) = 1) методом SLSQP.
    result = minimize(
        loss,
        x0=np.full(n_models, 1.0 / n_models),
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    return np.asarray(result.x, dtype=float)


def _stack_predictions(
    oof_log: np.ndarray,
    y_raw: np.ndarray,
    test_log: np.ndarray,
    n_splits: int = 5,
    n_bins: int = 10,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Обучает мета-модель RidgeCV по фолдам на OOF-предсказаниях."""
    splitter = QuantileStratifiedKFold(n_splits=n_splits, n_bins=n_bins, random_state=seed)
    y_log = np.log1p(y_raw)
    meta_oof = np.zeros(len(y_raw), dtype=float)
    meta_test_folds: list[np.ndarray] = []
    alphas = np.logspace(-3, 3, 25)

    for train_idx, val_idx in splitter.split(pd.DataFrame(oof_log), y_raw):
        meta = RidgeCV(alphas=alphas).fit(oof_log[train_idx], y_log[train_idx])
        meta_oof[val_idx] = meta.predict(oof_log[val_idx])
        meta_test_folds.append(meta.predict(test_log))

    coefs = np.asarray(RidgeCV(alphas=alphas).fit(oof_log, y_log).coef_, dtype=float).ravel()
    return meta_oof, np.mean(meta_test_folds, axis=0), coefs


def run_ensemble(
    runs_dir: Path,
    run_ids: list[str],
    method: Literal["mean", "weighted", "stack"] = "weighted",
    run_name: str | None = None,
    n_splits: int = 5,
    n_bins: int = 10,
    seed: int = SEED,
) -> EnsembleResult:
    """Строит ансамбль из сохранённых прогонов и сохраняет сабмит и метрики."""
    if len(run_ids) < 2:
        raise ValueError("Для ансамбля нужно минимум 2 прогона")

    train_ids, oof_raw, y_raw, test_ids, test_raw = _load_aligned_predictions(runs_dir, run_ids)
    # Ансамблируем в log1p-пространстве, чтобы линейная комбинация оптимизировала RMSLE.
    oof_log = np.log1p(np.clip(oof_raw, 0.0, None))
    test_log = np.log1p(np.clip(test_raw, 0.0, None))

    if method == "mean":
        weights = np.full(len(run_ids), 1.0 / len(run_ids))
        blend_oof_log, blend_test_log = oof_log @ weights, test_log @ weights
    elif method == "weighted":
        weights = _optimize_weights(oof_log, y_raw)
        blend_oof_log, blend_test_log = oof_log @ weights, test_log @ weights
    else:
        blend_oof_log, blend_test_log, weights = _stack_predictions(
            oof_log, y_raw, test_log, n_splits=n_splits, n_bins=n_bins, seed=seed
        )

    blend_oof = np.clip(np.expm1(blend_oof_log), 0.0, None)
    blend_test = np.clip(np.expm1(blend_test_log), 0.0, None)
    oof_score = rmsle(y_raw, blend_oof)
    weight_map = {run_id: round(float(w), 4) for run_id, w in zip(run_ids, weights, strict=True)}

    out_id = make_run_id(f"ensemble_{method}", run_name)
    out_dir = runs_dir / out_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": out_id,
        "method": method,
        "oof_score": oof_score,
        "source_runs": run_ids,
        "weights": weight_map,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.DataFrame({ID_COL: train_ids, "target": y_raw, "pred": blend_oof}).to_csv(
        out_dir / "oof.csv", index=False
    )
    pd.DataFrame({ID_COL: test_ids, "pred": blend_test}).to_csv(
        out_dir / "test_pred.csv", index=False
    )
    pd.DataFrame({ID_COL: test_ids, TARGET_COL: blend_test}).to_csv(
        out_dir / "submission.csv", index=False
    )

    upsert_experiment_log(
        runs_dir,
        {
            "run_id": out_id,
            "model": f"ensemble_{method}",
            "cv_mean": round(oof_score, 6),
            "cv_std": 0.0,
            "oof_score": round(oof_score, 6),
            "elapsed_sec": 0.0,
            "notes": ",".join(run_ids),
        },
    )
    return EnsembleResult(method=method, oof_score=oof_score, weights=weight_map, out_dir=out_dir)


def train_model(
    model_name: str,
    overrides: list[str] | None = None,
    run_name: str | None = None,
    drop_outliers: bool = False,
    n_splits: int = 5,
    runs_dir: Path = RUNS_DIR,
) -> tuple[CVResult, Path]:
    """Запускает обучение одной модели на CV и сохраняет артефакты."""
    spec = get_model_spec(model_name)
    params = parse_overrides(overrides)
    drop_ids = OUTLIER_IDS if drop_outliers else []

    X_train, y_train, X_test, train_ids, test_ids = load_data()
    result = run_cv(
        X_train,
        y_train,
        X_test,
        train_ids,
        spec,
        params=params,
        n_splits=n_splits,
        drop_ids=drop_ids,
    )
    out_dir = save_run(
        runs_dir,
        spec,
        params,
        result,
        train_ids,
        y_train,
        test_ids,
        run_name=run_name,
        drop_ids=drop_ids,
    )
    return result, out_dir


def run_benchmark(
    prefix: str = "bench",
    drop_outliers: bool = False,
    n_splits: int = 5,
    runs_dir: Path = RUNS_DIR,
) -> tuple[list[tuple[str, CVResult]], EnsembleResult]:
    """Прогоняет базовую тройку моделей и строит их взвешенный бленд."""
    drop_ids = OUTLIER_IDS if drop_outliers else []
    X_train, y_train, X_test, train_ids, test_ids = load_data()
    results: list[tuple[str, CVResult]] = []

    for model_name in BENCH_MODELS:
        spec = get_model_spec(model_name)
        result = run_cv(
            X_train,
            y_train,
            X_test,
            train_ids,
            spec,
            n_splits=n_splits,
            drop_ids=drop_ids,
        )
        run_id = f"{prefix}_{model_name}"
        save_run(
            runs_dir,
            spec,
            {},
            result,
            train_ids,
            y_train,
            test_ids,
            run_name=run_id,
            drop_ids=drop_ids,
        )
        results.append((run_id, result))

    run_ids = [run_id for run_id, _ in results]
    ens = run_ensemble(runs_dir, run_ids, method="weighted", run_name=f"{prefix}_blend")
    return results, ens


def load_experiments_table(runs_dir: Path = RUNS_DIR, top: int = 20) -> pd.DataFrame | None:
    """Возвращает отсортированную таблицу лучших прогонов из experiments.csv."""
    log_path = runs_dir / "experiments.csv"
    if not log_path.exists():
        return None
    return pd.read_csv(log_path).sort_values("oof_score", ascending=True).head(top)
