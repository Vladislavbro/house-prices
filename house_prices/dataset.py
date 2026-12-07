from pathlib import Path

import kagglehub
from loguru import logger
import typer

from house_prices.settings import settings

app = typer.Typer()


@app.command()
def main(
    competition: str = "house-prices-advanced-regression-techniques",
    output_dir: Path = settings.raw_data_dir,
) -> None:
    """Скачивает данные соревнования Kaggle в указанную директорию."""
    kagglehub.competition_download(competition, output_dir=str(output_dir))
    logger.success(f"Датасет скачан в {output_dir}")


if __name__ == "__main__":
    app()
