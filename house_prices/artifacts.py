from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from house_prices.cv import CVResult
from house_prices.features import make_features
from house_prices.settings import DataConfig, ExperimentConfig


def load_dataset(
    data_cfg: DataConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Загружает train и test, применяет фичи и отделяет id и таргет."""
    train_df = pd.read_csv(data_cfg.train_path)
    test_df = pd.read_csv(data_cfg.test_path)

    if data_cfg.drop_indices:
        train_df = train_df.drop(index=data_cfg.drop_indices, errors="ignore").reset_index(
            drop=True
        )

    train_ids = train_df.pop(data_cfg.id_col)
    test_ids = test_df.pop(data_cfg.id_col)
    y_train = train_df.pop(data_cfg.target_col)

    X_train = make_features(train_df, data_cfg)
    X_test = make_features(test_df, data_cfg)
    return X_train, y_train, X_test, train_ids, test_ids


def make_run_id(model_name: str, custom_name: str | None = None) -> str:
    """Формирует уникальный идентификатор директории прогона."""
    if custom_name:
        return custom_name
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"{stamp}_{model_name}"


def append_experiment_log(runs_dir: Path, row: dict[str, object]) -> None:
    """Добавляет строку с итогами прогона в общий файл experiments.csv."""
    log_path = runs_dir / "experiments.csv"
    frame = pd.DataFrame([row])
    if log_path.exists():
        existing = pd.read_csv(log_path)
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(log_path, index=False)


def save_run(
    runs_dir: Path,
    cfg: ExperimentConfig,
    result: CVResult,
    train_ids: pd.Series,
    y_train: pd.Series,
    test_ids: pd.Series,
    run_name: str | None = None,
    overrides: list[str] | None = None,
) -> Path:
    """Сохраняет конфиг, метрики, OOF, test-прогнозы и сабмит в папку прогона."""
    run_id = make_run_id(cfg.model.name, run_name)
    out_dir = runs_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    metrics = {
        "run_id": run_id,
        "model": cfg.model.name,
        "metric": cfg.cv.metric,
        "cv_mean": result.mean_score,
        "cv_std": result.std_score,
        "oof_score": result.oof_score,
        "fold_scores": result.fold_scores,
        "elapsed_sec": result.elapsed_sec,
        "overrides": overrides or [],
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    pd.DataFrame(
        {
            cfg.data.id_col: train_ids.to_numpy(),
            "target": y_train.to_numpy(),
            "pred": result.oof,
        }
    ).to_csv(out_dir / "oof.csv", index=False)

    pd.DataFrame(
        {
            cfg.data.id_col: test_ids.to_numpy(),
            "pred": result.test_preds,
        }
    ).to_csv(out_dir / "test_pred.csv", index=False)

    submission_pred: np.ndarray = result.test_preds
    if cfg.data.task == "binary":
        submission_pred = (submission_pred >= 0.5).astype(int)
    pd.DataFrame(
        {
            cfg.data.id_col: test_ids.to_numpy(),
            cfg.data.target_col: submission_pred,
        }
    ).to_csv(out_dir / "submission.csv", index=False)

    if result.feature_importance is not None:
        result.feature_importance.to_csv(out_dir / "feature_importance.csv", index=False)

    append_experiment_log(
        runs_dir,
        {
            "run_id": run_id,
            "model": cfg.model.name,
            "metric": cfg.cv.metric,
            "cv_mean": round(result.mean_score, 6),
            "cv_std": round(result.std_score, 6),
            "oof_score": round(result.oof_score, 6),
            "elapsed_sec": result.elapsed_sec,
            "overrides": " ".join(overrides or []),
        },
    )
    return out_dir
