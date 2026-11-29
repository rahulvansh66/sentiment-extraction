"""Load and validate config/config.yaml into typed dataclasses.

Infra identifiers live in SSM Parameter Store (written by Terraform) and are resolved with `load_infra`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    env: str
    region: str


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str
    train_file: str
    inference_file: str
    processed_dir: str
    n_folds: int = 5
    seed: int = 42
    test_size: float = 0.1


@dataclass(frozen=True)
class PreprocessConfig:
    runner: str = "local"
    tokenizer_name: str = "roberta-base"
    split_punct: bool = True
    fix_mojibake: bool = True
    max_len_multiple: int = 32
    instance_type: str = "ml.t3.medium"
    volume_size_gb: int = 5
    max_runtime_s: int = 1800


@dataclass(frozen=True)
class ModelConfig:
    name: str = "roberta-base"


@dataclass(frozen=True)
class TrainConfig:
    fold: int = 0
    epochs: int = 3
    lr: float = 3e-5
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    precision: str = "auto"
    evals_per_epoch: int = 1
    top_k: int = 20
    seed: int = 42
    save_model: bool = True
    train_eval_samples: int = 5000


@dataclass(frozen=True)
class PredictConfig:
    """Separate inference stage: the chosen finished model (fold ensemble) on data/processed/inference.csv."""
    instance_type: str = "ml.m5.xlarge"   # CPU SageMaker Processing job (no GPU quota needed)
    volume_size_gb: int = 10
    max_runtime_s: int = 3600
    batch_size: int = 64
    verify_on_test: bool = True           # re-score the labelled holdout with the same model as a sanity check
    verify_tolerance: float = 0.005       # max |verify_test_ensemble_jaccard - training's test_ensemble_jaccard|


@dataclass(frozen=True)
class SageMakerConfig:
    instance_type: str
    use_spot: bool
    volume_size_gb: int
    max_runtime_s: int
    max_wait_s: int
    gpu_image: str
    cpu_image: str


@dataclass(frozen=True)
class TrackingConfig:
    mlflow_experiment: str
    ssm_prefix: str
    cloudwatch_log_group: str = ""
    require_clean_git: bool = True


@dataclass(frozen=True)
class Config:
    project: ProjectConfig
    data: DataConfig
    preprocess: PreprocessConfig
    model: ModelConfig
    train: TrainConfig
    predict: PredictConfig
    sagemaker: SageMakerConfig
    tracking: TrackingConfig
    source_path: str = field(default="", compare=False)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("source_path")
        return d

    def image(self, kind: str) -> str:
        tmpl = self.sagemaker.gpu_image if kind == "gpu" else self.sagemaker.cpu_image
        return tmpl.format(region=self.project.region)


_SECTIONS = {
    "project": ProjectConfig, "data": DataConfig, "preprocess": PreprocessConfig, "model": ModelConfig,
    "train": TrainConfig, "predict": PredictConfig, "sagemaker": SageMakerConfig, "tracking": TrackingConfig,
}


def _build(cls, raw: dict, section: str):
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"config section '{section}': unknown keys {sorted(unknown)}")
    return cls(**raw)


def validate(cfg: Config) -> None:
    t, sm = cfg.train, cfg.sagemaker
    if cfg.preprocess.runner not in {"local", "sagemaker"}:
        raise ValueError(f"preprocess.runner must be 'local' or 'sagemaker', got {cfg.preprocess.runner!r}")
    if not sm.use_spot:
        raise ValueError("sagemaker.use_spot must be true (project policy: spot only)")
    if sm.max_wait_s < sm.max_runtime_s:
        raise ValueError("sagemaker.max_wait_s must be >= max_runtime_s for spot training")
    if not (-1 <= t.fold < cfg.data.n_folds):
        raise ValueError(f"train.fold must be in [-1, {cfg.data.n_folds - 1}]")
    if t.precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError(f"train.precision invalid: {t.precision}")
    if not (0 < t.lr < 1e-3):
        raise ValueError(f"train.lr out of range: {t.lr}")
    if not (0 <= t.warmup_ratio < 1):
        raise ValueError("train.warmup_ratio must be in [0, 1)")
    if not (0 <= cfg.data.test_size < 0.5):
        raise ValueError(f"data.test_size must be in [0, 0.5), got {cfg.data.test_size}")
    if cfg.predict.batch_size < 1 or not (0 <= cfg.predict.verify_tolerance < 1):
        raise ValueError("predict.batch_size must be >= 1 and predict.verify_tolerance in [0, 1)")
    if t.train_eval_samples < 0:
        raise ValueError("train.train_eval_samples must be >= 0 (0 disables train-split metrics)")


def load_config(path: str | Path = DEFAULT_CONFIG, overrides: dict | None = None) -> Config:
    """Load YAML, apply dotted overrides (e.g. {"train.lr": 2e-5}), validate."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        section, name = key.split(".", 1)
        raw.setdefault(section, {})[name] = value
    missing = set(_SECTIONS) - set(raw)
    if missing:
        raise ValueError(f"config missing sections: {sorted(missing)}")
    cfg = Config(**{s: _build(cls, raw[s] or {}, s) for s, cls in _SECTIONS.items()}, source_path=str(path))
    validate(cfg)
    return cfg


@dataclass(frozen=True)
class Infra:
    bucket: str
    role_arn: str
    secret_arn: str


def load_infra(cfg: Config, session=None) -> Infra:
    """Read Terraform-managed identifiers from SSM Parameter Store."""
    import boto3

    session = session or boto3.Session(region_name=cfg.project.region)
    ssm = session.client("ssm")
    prefix = cfg.tracking.ssm_prefix.rstrip("/")
    names = {k: f"{prefix}/{k}" for k in ("bucket", "role_arn", "secret_arn")}
    resp = ssm.get_parameters(Names=list(names.values()))
    found = {p["Name"]: p["Value"] for p in resp["Parameters"]}
    missing = [n for n in names.values() if n not in found]
    if missing:
        raise RuntimeError(f"SSM parameters missing (run terraform apply in infra/terraform/envs/dev): {missing}")
    return Infra(**{k: found[n] for k, n in names.items()})
