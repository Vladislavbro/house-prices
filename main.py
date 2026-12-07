from typing import Annotated, Literal

from loguru import logger
import typer

from house_prices.config import MODELS, RUNS_DIR
from house_prices.runs import load_experiments_table, run_benchmark, run_ensemble, train_model

app = typer.Typer(no_args_is_help=True)


@app.command()
def train(
    model: Annotated[str, typer.Argument(help="Имя модели из config.MODELS")],
    overrides: Annotated[list[str] | None, typer.Argument(help="Параметры key=value")] = None,
    name: Annotated[str | None, typer.Option("--name", help="Имя папки прогона")] = None,
    drop_outliers: Annotated[bool, typer.Option("--drop-outliers")] = False,
    n_splits: Annotated[int, typer.Option("--splits")] = 5,
) -> None:
    """Обучает модель на CV и сохраняет артефакты прогона."""
    res, out_dir = train_model(model, overrides, name, drop_outliers, n_splits)
    logger.success(
        f"{model} | CV {res.mean_score:.5f} ± {res.std_score:.5f} | "
        f"OOF {res.oof_score:.5f} | {res.elapsed_sec}s -> {out_dir}"
    )


@app.command()
def bench(
    name: Annotated[str, typer.Option("--name", help="Префикс имени прогонов")] = "bench",
    drop_outliers: Annotated[bool, typer.Option("--drop-outliers")] = False,
    n_splits: Annotated[int, typer.Option("--splits")] = 5,
) -> None:
    """Прогоняет базовую тройку моделей и их взвешенный бленд."""
    results, ens = run_benchmark(name, drop_outliers, n_splits)
    for run_id, res in results:
        logger.info(
            f"{run_id:20s} | CV {res.mean_score:.5f} ± {res.std_score:.5f} | "
            f"OOF {res.oof_score:.5f} ({res.elapsed_sec}s)"
        )
    logger.success(f"{name}_blend | OOF {ens.oof_score:.5f} | weights={ens.weights}")


@app.command()
def blend(
    run_ids: Annotated[list[str], typer.Argument(help="Папки прогонов из runs/")],
    method: Annotated[Literal["mean", "weighted", "stack"], typer.Option("--method")] = "weighted",
    name: Annotated[str | None, typer.Option("--name", help="Имя папки ансамбля")] = None,
) -> None:
    """Объединяет OOF- и test-предсказания выбранных прогонов."""
    ens = run_ensemble(RUNS_DIR, run_ids, method=method, run_name=name)
    logger.success(
        f"ensemble_{ens.method} | OOF {ens.oof_score:.5f} | weights={ens.weights} -> {ens.out_dir}"
    )


@app.command("list-models")
def list_models() -> None:
    """Выводит доступные пресеты моделей."""
    for model_name, spec in MODELS.items():
        tag = "linear" if spec.is_linear else "tree"
        typer.echo(f"{model_name:12s} prep={tag:6s} params={spec.params}")


@app.command()
def runs(top: Annotated[int, typer.Option("--top")] = 20) -> None:
    """Показывает таблицу экспериментов из runs/experiments.csv."""
    df = load_experiments_table(RUNS_DIR, top=top)
    typer.echo("Прогонов пока нет." if df is None else df.to_string(index=False))


if __name__ == "__main__":
    app()
