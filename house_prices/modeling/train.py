from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer

from house_prices.config import config

app = typer.Typer()


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    features_path: Path = config.processed_data_dir / "features.csv",
    labels_path: Path = config.processed_data_dir / "labels.csv",
    model_path: Path = config.models_dir / "model.pkl",
    # -----------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Training some model...")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Something happened for iteration 5.")
    logger.success("Modeling training complete.")
    # -----------------------------------------


if __name__ == "__main__":
    app()
