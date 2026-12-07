from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from house_prices.config import get_model_spec, parse_overrides
from house_prices.pipeline import QuantileStratifiedKFold, run_cv
from house_prices.runs import run_ensemble, save_run


def _make_synthetic_dataset(
    n_train: int = 60, n_test: int = 20
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Генерирует синтетический датасет с числовыми, порядковыми и номинальными фичами."""
    rng = np.random.default_rng(7)
    train_ids = pd.Series(np.arange(1, n_train + 1), name="Id")
    test_ids = pd.Series(np.arange(n_train + 1, n_train + n_test + 1), name="Id")
    X = pd.DataFrame(
        {
            "num": rng.uniform(10.0, 100.0, size=n_train),
            "ExterQual": rng.choice(["TA", "Gd", "Ex"], size=n_train),
            "cat": rng.choice(["A", "B", "C"], size=n_train),
        }
    )
    X_test = pd.DataFrame(
        {
            "num": rng.uniform(10.0, 100.0, size=n_test),
            "ExterQual": rng.choice(["TA", "Gd", "Ex"], size=n_test),
            "cat": rng.choice(["A", "B", "D"], size=n_test),
        }
    )
    y = pd.Series(1000.0 + 15.0 * X["num"] + rng.normal(0, 20, size=n_train))
    return X, y, X_test, train_ids, test_ids


def test_parse_overrides_parses_typed_and_string_values() -> None:
    """Проверяет парсинг числовых, списочных и строковых CLI-оверрайдов."""
    parsed = parse_overrides(["depth=4", "learning_rate=0.05", "loss=RMSE", "l1=[0.1, 0.5]"])
    assert parsed == {"depth": 4, "learning_rate": 0.05, "loss": "RMSE", "l1": [0.1, 0.5]}


def test_quantile_stratified_kfold_covers_all_rows_without_overlap() -> None:
    """Проверяет отсутствие пересечений и полное покрытие индексов в квантильном CV."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=100)})
    y = pd.Series(rng.lognormal(mean=10.0, sigma=0.5, size=100))

    splitter = QuantileStratifiedKFold(n_splits=5, n_bins=5, random_state=42)
    assert splitter.get_n_splits() == 5

    val_indices: list[int] = []
    for train_idx, val_idx in splitter.split(X, y):
        assert set(train_idx).isdisjoint(set(val_idx))
        val_indices.extend(val_idx.tolist())

    assert sorted(val_indices) == list(range(100))


def test_drop_ids_filters_only_train_folds_and_preserves_full_oof() -> None:
    """Проверяет, что исключение выбросов по Id не уменьшает размер OOF."""
    X, y, X_test, train_ids, _ = _make_synthetic_dataset()
    y_with_outliers = y.copy()
    y_with_outliers.iloc[0] = 1e7
    y_with_outliers.iloc[1] = 1e7

    spec = get_model_spec("ridge")
    res_full = run_cv(X, y_with_outliers, X_test, train_ids, spec, n_splits=3, n_bins=3)
    res_clean = run_cv(
        X, y_with_outliers, X_test, train_ids, spec, n_splits=3, n_bins=3, drop_ids=[1, 2]
    )

    assert len(res_clean.oof) == len(X)
    assert np.isfinite(res_clean.oof_score)
    assert not np.allclose(res_full.oof, res_clean.oof)


def test_end_to_end_cv_upsert_and_ensembles(tmp_path: Path) -> None:
    """Проверяет CV, перезапись в experiments.csv и weighted/stack ансамбли."""
    X, y, X_test, train_ids, test_ids = _make_synthetic_dataset()

    spec_ridge = get_model_spec("ridge")
    spec_huber = get_model_spec("huber")

    res_ridge = run_cv(X, y, X_test, train_ids, spec_ridge, n_splits=3, n_bins=3)
    res_huber = run_cv(X, y, X_test, train_ids, spec_huber, n_splits=3, n_bins=3)

    dir_a = save_run(tmp_path, spec_ridge, {}, res_ridge, train_ids, y, test_ids, "run_a")
    save_run(tmp_path, spec_ridge, {}, res_ridge, train_ids, y, test_ids, "run_a")
    dir_b = save_run(tmp_path, spec_huber, {}, res_huber, train_ids, y, test_ids, "run_b")

    log_df = pd.read_csv(tmp_path / "experiments.csv")
    assert list(log_df["run_id"]).count("run_a") == 1

    ens_w = run_ensemble(tmp_path, [dir_a.name, dir_b.name], method="weighted", run_name="ens_w")
    ens_s = run_ensemble(
        tmp_path, [dir_a.name, dir_b.name], method="stack", run_name="ens_s", n_splits=3, n_bins=3
    )

    assert (ens_w.out_dir / "submission.csv").exists()
    assert (ens_s.out_dir / "submission.csv").exists()
    assert np.isfinite(ens_w.oof_score)
    assert np.isfinite(ens_s.oof_score)


def test_ensemble_raises_on_mismatched_oof_ids(tmp_path: Path) -> None:
    """Проверяет ошибку ансамбля при несовпадающих идентификаторах в OOF."""
    X, y, X_test, train_ids, test_ids = _make_synthetic_dataset()
    spec = get_model_spec("ridge")
    res = run_cv(X, y, X_test, train_ids, spec, n_splits=3, n_bins=3)

    save_run(tmp_path, spec, {}, res, train_ids, y, test_ids, "run_1")
    save_run(tmp_path, spec, {}, res, train_ids + 1000, y, test_ids, "run_2")

    with pytest.raises(ValueError, match="не совпадают"):
        run_ensemble(tmp_path, ["run_1", "run_2"], method="mean")
