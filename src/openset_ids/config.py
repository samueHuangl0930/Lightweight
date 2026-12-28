"""Typed configuration: ``default.yaml`` <- dataset file <- command-line overrides."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml


@dataclass
class DataConfig:
    name: str
    known: list[str]
    unknown: list[str]
    class_counts: dict[str, int]
    root: str
    test_size: float
    resample_before_split: bool
    scale_quantiles: list[float]
    clip_margin: float


@dataclass
class ModelConfig:
    encoder_hidden: list[int]
    latent_dim: int
    teacher_hidden: list[int]
    student_hidden: int


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    kl_weight: float
    lr_schedule: str = "cosine"


@dataclass
class EVTConfig:
    rule: str
    per_class: bool
    tail_min: float
    tail_max: float
    min_r2: float
    risk: float


@dataclass
class UpdateConfig:
    temperature: float
    alpha: float
    init_from_teacher: bool
    samples_per_class: int
    sampling_ratios: list[float]


@dataclass
class BaselineConfig:
    openmax_hidden: list[int]
    openmax_tail: int
    openmax_alpha: int
    evm_tail: int
    evm_cover: float
    evm_max_per_class: int
    evm_known_reject: float


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    train: TrainConfig
    evt: EVTConfig
    update: UpdateConfig
    baselines: BaselineConfig
    seeds: list[int]
    device: str
    openness_unknown_orders: list[str] = field(default_factory=list)

    @property
    def torch_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        both_sections = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merge(out[key], value) if both_sections else value
    return out


def _build(cls, raw: dict, path: str = ""):
    hints = typing.get_type_hints(cls)
    unknown = set(raw) - set(hints)
    if unknown:
        raise ValueError(f"Unknown config key(s): {', '.join(sorted(path + k for k in unknown))}")
    kwargs = {
        k: _build(hints[k], v, f"{path}{k}.") if dataclasses.is_dataclass(hints[k]) else v
        for k, v in raw.items()
    }
    return cls(**kwargs)


def load_config(dataset: str, config_dir: str | Path = "configs", overrides=()) -> Config:
    """Load a dataset's config. ``overrides`` are ``section.key=value`` strings (YAML values)."""
    config_dir = Path(config_dir)
    raw: dict = {}
    for file in (config_dir / "default.yaml", config_dir / "datasets" / f"{dataset}.yaml"):
        raw = _merge(raw, yaml.safe_load(file.read_text(encoding="utf-8")))
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        nested = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            nested = {part: nested}
        raw = _merge(raw, nested)
    return _build(Config, raw)
