"""MLflow (DagsHub) helpers.

Credentials:
- locally: MLFLOW_TRACKING_URI / _USERNAME / _PASSWORD from the repo's .env
- inside SageMaker jobs: the Secrets Manager secret whose ARN is passed in MLFLOW_SECRET_ARN (no creds in job env)

Flow: the launcher creates the run (params, lineage tags, resolved config) and passes MLFLOW_RUN_ID to the job.
The job resumes that same run to log step metrics and artifacts. The launcher then adds the final status tags.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from sentiment_extraction.config import REPO_ROOT

MLFLOW_KEYS = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")


def load_local_credentials(env_file: Path = REPO_ROOT / ".env") -> dict:
    """Read MLFLOW_* from .env into os.environ (without overriding values already set)."""
    found = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k in MLFLOW_KEYS:
                    found[k] = v
    for k, v in found.items():
        os.environ.setdefault(k, v)
    missing = [k for k in MLFLOW_KEYS if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"MLflow credentials missing: {missing} (expected in .env)")
    return {k: os.environ[k] for k in MLFLOW_KEYS}


def load_secret_credentials(secret_arn: str, region: str) -> None:
    import boto3

    value = boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId=secret_arn)["SecretString"]
    for k, v in json.loads(value).items():
        if k in MLFLOW_KEYS:
            os.environ[k] = v


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def create_run(experiment: str, run_name: str, params: dict, tags: dict, artifacts: dict[str, str] | None = None) -> str:
    """Create a run from the launcher and return its id. `artifacts` maps artifact filename -> text content."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_experiment(experiment)
    exp = mlflow.get_experiment_by_name(experiment)
    client = MlflowClient()
    run = client.create_run(exp.experiment_id, run_name=run_name, tags={k: str(v) for k, v in tags.items()})
    rid = run.info.run_id
    from mlflow.entities import Param
    flat = [Param(k, str(v)[:6000]) for k, v in flatten(params).items()]
    for i in range(0, len(flat), 100):
        client.log_batch(rid, params=flat[i:i + 100])
    for name, text in (artifacts or {}).items():
        client.log_text(rid, text, name)
    return rid


def set_tags(run_id: str, tags: dict) -> None:
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    for k, v in tags.items():
        client.set_tag(run_id, k, str(v))


def finish_run(run_id: str, status: str) -> None:
    """status: FINISHED | FAILED | KILLED."""
    from mlflow.tracking import MlflowClient

    MlflowClient().set_terminated(run_id, status=status)


class JobLogger:
    """Used inside the training container: prints metric lines (for SageMaker) and mirrors them to MLflow.

    Tracking failures never kill the job; they are printed and logging continues with stdout only.
    """

    def __init__(self, run_id: str | None):
        self.run_id, self.client = run_id, None
        if run_id:
            try:
                from mlflow.tracking import MlflowClient
                self.client = MlflowClient()
                self.client.set_tag(run_id, "job_started", "true")
            except Exception as ex:
                print(f"mlflow disabled: {ex}", flush=True)
                self.client = None

    def __call__(self, metrics: dict, step: int | None = None) -> None:
        from sentiment_extraction.training.trainer import format_metrics

        print(format_metrics(metrics), flush=True)
        if self.client:
            try:
                import time

                from mlflow.entities import Metric
                ts = int(time.time() * 1000)
                fold = metrics.get("fold")
                prefix = "" if fold is None else f"fold{fold}."  # steps restart per fold
                items = [Metric(f"{prefix}{k}", float(v), ts, step or 0)
                         for k, v in metrics.items() if k != "fold"]
                self.client.log_batch(self.run_id, metrics=items)
            except Exception as ex:
                print(f"mlflow logging failed: {ex}", flush=True)

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        if self.client:
            try:
                self.client.log_artifacts(self.run_id, local_dir, artifact_path)
            except Exception as ex:
                print(f"mlflow artifact upload failed: {ex}", flush=True)
