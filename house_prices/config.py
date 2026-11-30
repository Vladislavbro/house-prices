from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    proj_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = proj_root / "data"
    raw_data_dir: Path = data_dir / "raw"
    interim_data_dir: Path = data_dir / "interim"
    processed_data_dir: Path = data_dir / "processed"
    external_data_dir: Path = data_dir / "external"
    models_dir: Path = proj_root / "models"
    reports_dir: Path = proj_root / "reports"
    figures_dir: Path = reports_dir / "figures"


config = Config()
