from pathlib import Path

import numpy as np
import pandas as pd

from house_prices.configs import build_experiment
from house_prices.cv import QuantileStratifiedKFold, run_cv
from house_prices.ensembles import run_ensemble
from house_prices.preprocessing import SkewLogTransformer


def test_apply_overrides_updates_nested_and_shorthand_params() -> None:
    """Проверяет переопределение вложенных и коротких параметров через CLI-строки."""
    cfg = build_experiment(
        "catboost",
        ["depth=4", "cv.n_splits=3", "data.drop_indices=[523, 1298]"],
    )
    assert cfg.model.params["depth"] == 4
    assert cfg.cv.n_splits == 3
    assert cfg.data.drop_indices == [523, 1298]


def test_quantile_stratified_kfold_covers_all_rows_without_overlap() -> None:
    """Проверяет отсутствие пересечений и полное покрытие индексов в квантильном CV."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=100)})
    y = pd.Series(rng.lognormal(mean=10.0, sigma=0.5, size=100))

    splitter = QuantileStratifiedKFold(n_splits=5, n_bins=5, random_state=42)
    val_indices: list[int] = []
    for train_idx, val_idx in splitter.split(X, y):
        assert set(train_idx).isdisjoint(set(val_idx))
        val_indices.extend(val_idx.tolist())

    assert sorted(val_indices) == list(range(100))


def test_skew_log_transformer_fits_only_on_train() -> None:
    """Проверяет, что логарифмирование скошенных фич обучается только на трейне."""
    train = pd.DataFrame({"skewed": [0.0, 1.0, 2.0, 100.0, 500.0], "sym": [1.0, 2.0, 3.0, 4.0, 5.0]})
    test = pd.DataFrame({"skewed": [10.0, 20.0], "sym": [0.0, 1000.0]})

    transformer = SkewLogTransformer(threshold=0.75).fit(train)
    transformed = transformer.transform(test)

    assert "skewed" in transformer.skewed_cols_
    assert "sym" not in transformer.skewed_cols_
    assert np.allclose(transformed["skewed"], np.log1p(test["skewed"]))
    assert np.allclose(transformed["sym"], test["sym"])


def test_end_to_end_cv_and_ensemble_on_synthetic_data(tmp_path: Path) -> None:
    """Проверяет сквозной прогон CV и ансамбля на синтетических данных."""
    rng = np.random.default_rng(7)
    n_train, n_test = 60, 20
    train_df = pd.DataFrame(
        {
            "Id": np.arange(n_train),
            "num": rng.uniform(10.0, 100.0, size=n_train),
            "ExterQual": rng.choice(["TA", "Gd", "Ex"], size=n_train),
            "cat": rng.choice(["A", "B", "C"], size=n_train),
        }
    )
    test_df = pd.DataFrame(
        {
            "Id": np.arange(n_train, n_train + n_test),
            "num": rng.uniform(10.0, 100.0, size=n_test),
            "ExterQual": rng.choice(["TA", "Gd", "Ex"], size=n_test),
            "cat": rng.choice(["A", "B", "D"], size=n_test),
        }
    )
    y = pd.Series(1000.0 + 15.0 * train_df["num"] + rng.normal(0, 20, size=n_train))
    X = train_df.drop(columns=["Id"])
    X_test = test_df.drop(columns=["Id"])

    cfg_ridge = build_experiment("ridge", ["cv.n_splits=3", "cv.n_bins=3"])
    cfg_huber = build_experiment("huber", ["cv.n_splits=3", "cv.n_bins=3"])

    res_ridge = run_cv(X, y, X_test, cfg_ridge)
    res_huber = run_cv(X, y, X_test, cfg_huber)

    assert len(res_ridge.oof) == n_train
    assert len(res_ridge.test_preds) == n_test
    assert np.isfinite(res_ridge.oof_score)

    from house_prices.artifacts import save_run

    dir_a = save_run(tmp_path, cfg_ridge, res_ridge, train_df["Id"], y, test_df["Id"], "run_a")
    dir_b = save_run(tmp_path, cfg_huber, res_huber, train_df["Id"], y, test_df["Id"], "run_b")
    ens = run_ensemble(tmp_path, [dir_a.name, dir_b.name], method="weighted", run_name="ens_1")

    assert (ens.out_dir / "submission.csv").exists()
    assert np.isfinite(ens.oof_score)
