from typing import Annotated, Literal

from loguru import logger
import pandas as pd
import typer

from house_prices.artifacts import load_dataset, save_run
from house_prices.configs import MODELS, build_experiment
from house_prices.cv import is_higher_better, run_cv
from house_prices.ensembles import run_ensemble
from house_prices.settings import settings

app = typer.Typer(no_args_is_help=True)


@app.command()
def train(
    model: Annotated[str, typer.Argument(help="Имя пресета модели из configs.MODELS")],
    param: Annotated[
        list[str] | None,
        typer.Option("-p", "--param", help="Оверрайд параметра формата key=value"),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Кастомное имя папки прогона в runs/"),
    ] = None,
) -> None:
    """Обучает модель на CV и сохраняет артефакты прогона."""
    cfg = build_experiment(model, param)
    X_train, y_train, X_test, train_ids, test_ids = load_dataset(cfg.data)
    result = run_cv(X_train, y_train, X_test, cfg)
    out_dir = save_run(
        settings.runs_dir,
        cfg,
        result,
        train_ids,
        y_train,
        test_ids,
        run_name=name,
        overrides=param,
    )
    logger.success(
        f"{cfg.model.name} | {cfg.cv.metric}: "
        f"CV {result.mean_score:.5f} ± {result.std_score:.5f} | "
        f"OOF {result.oof_score:.5f} | {result.elapsed_sec}s -> {out_dir}"
    )


@app.command()
def blend(
    run_ids: Annotated[list[str], typer.Argument(help="Список папок прогонов из runs/")],
    method: Annotated[
        Literal["mean", "weighted", "stack"],
        typer.Option("--method", help="Метод ансамблирования"),
    ] = "weighted",
    name: Annotated[
        str | None,
        typer.Option("--name", help="Кастомное имя папки ансамбля в runs/"),
    ] = None,
) -> None:
    """Объединяет OOF- и test-предсказания выбранных прогонов."""
    result = run_ensemble(settings.runs_dir, run_ids, method=method, run_name=name)
    logger.success(
        f"ensemble_{result.method} | OOF {result.oof_score:.5f} | "
        f"weights={result.weights} -> {result.out_dir}"
    )


@app.command("list-models")
def list_models() -> None:
    """Выводит доступные пресеты моделей."""
    for model_name, model_cfg in MODELS.items():
        typer.echo(
            f"{model_name:12s} kind={model_cfg.kind:10s} "
            f"prep={model_cfg.preprocessing.preset:6s} params={model_cfg.params}"
        )


@app.command()
def runs(
    top: Annotated[int, typer.Option("--top", help="Сколько лучших прогонов показать")] = 20,
) -> None:
    """Показывает отсортированную таблицу экспериментов из runs/experiments.csv."""
    log_path = settings.runs_dir / "experiments.csv"
    if not log_path.exists():
        typer.echo("Прогонов пока нет.")
        return
    df = pd.read_csv(log_path)
    ascending = not is_higher_better(str(df["metric"].iloc[-1]))
    df = df.sort_values("oof_score", ascending=ascending).head(top)
    typer.echo(df.to_string(index=False))


if __name__ == "__main__":
    app()
