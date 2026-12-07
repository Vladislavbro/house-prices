from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml


class Settings(BaseSettings):
    """Хранит глобальные пути и настройки окружения проекта."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    proj_root: Path = Path(__file__).resolve().parents[1]
    seed: int = 42

    @property
    def data_dir(self) -> Path:
        """Возвращает путь к директории данных."""
        return self.proj_root / "data"

    @property
    def raw_data_dir(self) -> Path:
        """Возвращает путь к сырым данным."""
        return self.data_dir / "raw"

    @property
    def runs_dir(self) -> Path:
        """Возвращает путь к директории прогонов."""
        return self.proj_root / "runs"


class DataConfig(BaseModel):
    """Описывает схему датасета, колонки и правила очистки."""

    train_path: Path
    test_path: Path
    id_col: str
    target_col: str
    task: Literal["regression", "binary"] = "regression"
    target_transform: Literal["none", "log1p"] = "none"
    drop_indices: list[int] = Field(default_factory=list)
    drop_cols: list[str] = Field(default_factory=list)
    num_zero_fill_cols: list[str] = Field(default_factory=list)
    cat_none_fill_cols: list[str] = Field(default_factory=list)
    ordinal_mappings: dict[str, list[str]] = Field(default_factory=dict)
    force_cat_cols: list[str] = Field(default_factory=list)


class PreprocessingConfig(BaseModel):
    """Описывает параметры препроцессинга признаков."""

    preset: Literal["linear", "tree", "nn"] = "linear"
    num_impute: Literal["median", "mean"] = "median"
    cat_impute: Literal["most_frequent", "constant"] = "constant"
    cat_encoding: Literal["onehot", "target", "ordinal", "native"] = "onehot"
    scale_num: bool = True
    skew_threshold: float | None = None


class CVConfig(BaseModel):
    """Описывает стратегию кросс-валидации и метрику."""

    strategy: Literal["kfold", "stratified_regression", "stratified"] = "stratified_regression"
    n_splits: int = 5
    n_bins: int = 10
    shuffle: bool = True
    metric: Literal["rmse", "rmsle", "mae", "roc_auc", "accuracy"] = "rmsle"


class ModelConfig(BaseModel):
    """Описывает модель, её препроцессинг и гиперпараметры."""

    name: str
    kind: Literal["ridge", "lasso", "elasticnet", "huber", "catboost", "lightgbm"]
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    params: dict[str, Any] = Field(default_factory=dict)
    use_eval_set: bool = False


class ExperimentConfig(BaseModel):
    """Объединяет полную конфигурацию одного эксперимента."""

    seed: int = 42
    data: DataConfig
    cv: CVConfig = Field(default_factory=CVConfig)
    model: ModelConfig


def _set_nested(mapping: dict[str, Any], path: list[str], value: Any) -> None:
    """Устанавливает значение во вложенном словаре по пути ключей."""
    current = mapping
    for key in path[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[path[-1]] = value


def apply_overrides(cfg: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    """Накладывает CLI-оверрайды формата key=value и перевалидирует конфиг."""
    if not overrides:
        return cfg

    payload = cfg.model_dump(mode="python")
    top_keys = set(ExperimentConfig.model_fields)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Ожидается формат key=value, получено: {item}")
        raw_key, raw_val = item.split("=", 1)
        value = yaml.safe_load(raw_val)
        parts = raw_key.split(".")
        if parts[0] not in top_keys:
            parts = ["model", "params", *parts]
        _set_nested(payload, parts, value)

    return ExperimentConfig.model_validate(payload)


settings = Settings()
