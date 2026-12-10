"""Read configs/experiments.toml into typed settings.

A missing, unknown or wrongly typed setting stops the command before any work.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_type_hints

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "configs" / "experiments.toml"


class SetupError(Exception):
    """An expected problem with settings, files or the environment."""


@dataclass(frozen=True)
class Paths:
    data_root: Path
    runs_root: Path


@dataclass(frozen=True)
class Kit:
    repo: str
    commit: str
    train: str
    dev: str
    heldout: str
    task12_train: str
    sha256: dict[str, str]


@dataclass(frozen=True)
class TeamLabels:
    file: str
    sha256: str


@dataclass(frozen=True)
class Training:
    max_length: int
    batch_size: int
    eval_batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    seeds: list[int]
    validation_fraction: float
    validation_seed: int


@dataclass(frozen=True)
class Distillation:
    alpha: float
    temperature: float
    folds: int


@dataclass(frozen=True)
class Scoring:
    threshold: float
    bootstrap_resamples: int
    bootstrap_seed: int


@dataclass(frozen=True)
class ModalSettings:
    profile: str
    price_per_hour: float


@dataclass(frozen=True)
class Settings:
    paths: Paths
    kit: Kit
    team_labels: TeamLabels
    encoders: dict[str, str]
    training: Training
    distillation: Distillation
    scoring: Scoring
    modal: ModalSettings


def _build(cls: type, raw: Any, where: str) -> Any:
    """Make one settings class from a TOML table, checking names and types."""
    if not isinstance(raw, dict):
        raise SetupError(f"{CONFIG_FILE.name}: [{where}] must be a table")
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - names)
    missing = sorted(names - set(raw))
    if unknown or missing:
        raise SetupError(
            f"{CONFIG_FILE.name}: [{where}] has unknown settings {unknown} "
            f"or missing settings {missing}"
        )
    values = {}
    for name in names:
        value, hint = raw[name], hints[name]
        if hint is Path:
            if not isinstance(value, str):
                raise SetupError(f"{CONFIG_FILE.name}: {where}.{name} must be text")
            value = Path(value).expanduser()
        elif hint is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        elif hint == list[int]:
            if not (isinstance(value, list) and all(type(v) is int for v in value)):
                raise SetupError(f"{CONFIG_FILE.name}: {where}.{name} must be a list of integers")
        elif hint == dict[str, str]:
            if not (isinstance(value, dict) and all(isinstance(v, str) for v in value.values())):
                raise SetupError(f"{CONFIG_FILE.name}: {where}.{name} must map text to text")
        elif type(value) is not hint:
            raise SetupError(f"{CONFIG_FILE.name}: {where}.{name} must be {hint.__name__}")
        values[name] = value
    return cls(**values)


def load_settings(path: Path = CONFIG_FILE) -> Settings:
    if not path.exists():
        raise SetupError(f"{path} not found: run the command from the repository folder")
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    tables = {
        "paths": Paths,
        "kit": Kit,
        "team_labels": TeamLabels,
        "training": Training,
        "distillation": Distillation,
        "scoring": Scoring,
        "modal": ModalSettings,
    }
    unknown = sorted(set(raw) - set(tables) - {"encoders"})
    if unknown or "encoders" not in raw:
        raise SetupError(f"{path.name}: unknown tables {unknown} or no [encoders] table")
    built = {name: _build(cls, raw.get(name), name) for name, cls in tables.items()}
    encoders = raw["encoders"]
    if not all(isinstance(v, str) for v in encoders.values()):
        raise SetupError(f"{path.name}: [encoders] values must be Hugging Face model names")
    return Settings(encoders=encoders, **built)
