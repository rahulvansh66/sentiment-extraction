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


def _read_env_file(env_file: Path) -> dict:
    found = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                found[k.strip()] = v.strip().strip('"').strip("'")
    return found


def _authenticates(uri: str, user: str, password: str) -> bool:
    import requests

    r = requests.get(f"{uri.rstrip('/')}/api/2.0/mlflow/experiments/search", params={"max_results": 1},
                     auth=(user, password), timeout=30)
    return r.status_code == 200


def load_local_credentials(env_file: Path = REPO_ROOT / ".env") -> dict:
    """Resolve working DagsHub MLflow credentials from .env (or the environment) into os.environ.

    The password candidates are MLFLOW_TRACKING_PASSWORD, then DAGSHUB_TOKEN (DagsHub accepts an access token as
    the MLflow password). The first one the server accepts is used, so a stale value fails over instead of
    silently disabling tracking.
    """
    env = {**_read_env_file(env_file), **{k: v for k, v in os.environ.items() if k in MLFLOW_KEYS + ("DAGSHUB_TOKEN",)}}
    uri, user = env.get("MLFLOW_TRACKING_URI"), env.get("MLFLOW_TRACKING_USERNAME")
    if not uri or not user:
        raise RuntimeError("MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME missing (expected in .env)")
    for source in ("MLFLOW_TRACKING_PASSWORD", "DAGSHUB_TOKEN"):
        password = env.get(source)
        if password and _authenticates(uri, user, password):
            if source != "MLFLOW_TRACKING_PASSWORD":
                print(f"note: MLFLOW_TRACKING_PASSWORD rejected by {uri}; using {source}", flush=True)
            os.environ.update({"MLFLOW_TRACKING_URI": uri, "MLFLOW_TRACKING_USERNAME": user,
                               "MLFLOW_TRACKING_PASSWORD": password})
            return {k: os.environ[k] for k in MLFLOW_KEYS}
    raise RuntimeError(f"No credential in .env authenticates against {uri} (tried MLFLOW_TRACKING_PASSWORD, DAGSHUB_TOKEN)")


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


def log_metrics(run_id: str, metrics: dict, step: int = 0) -> None:
    """Log numeric values as metrics (sortable and plottable across runs in the MLflow UI, unlike tags)."""
    import time

    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    ts = int(time.time() * 1000)
    items = [Metric(k, float(v), ts, step) for k, v in metrics.items() if isinstance(v, (int, float))
             and not isinstance(v, bool)]
    if items:
        MlflowClient().log_batch(run_id, metrics=items)


def dataset_inputs(datasets: dict[str, tuple[str, str]], context: str = "training") -> list:
    """{name: (dvc_md5, source_uri)} -> MLflow DatasetInputs. Shown in the run's Datasets panel; the digest is the
    DVC md5, so two runs trained on identical data show the same digest."""
    from mlflow.entities import Dataset, DatasetInput, InputTag

    return [DatasetInput(Dataset(name=name, digest=md5[:36], source_type="s3", source=json.dumps({"uri": uri})),
                         tags=[InputTag("mlflow.data.context", context)])
            for name, (md5, uri) in datasets.items()]


def log_datasets(run_id: str, datasets: dict[str, tuple[str, str]], context: str = "training") -> None:
    """context: "training" (what a model was fit on), "source" (raw input), "output" (what a run produced)."""
    from mlflow.tracking import MlflowClient

    MlflowClient().log_inputs(run_id, datasets=dataset_inputs(datasets, context))


def log_text(run_id: str, text: str, artifact_file: str) -> None:
    from mlflow.tracking import MlflowClient

    MlflowClient().log_text(run_id, text, artifact_file)


def register_model_version(name: str, source: str, run_id: str, tags: dict) -> str:
    """Create a version of registered model `name` whose source is the model artifact (S3 URI) and whose run is the
    training run, so registry -> run -> commit/data/params is one click each way. Returns the version number."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    try:
        client.create_registered_model(name, description="RoBERTa-base + QA head for tweet sentiment span extraction")
    except MlflowException as ex:
        if "RESOURCE_ALREADY_EXISTS" not in str(ex) and "already exists" not in str(ex).lower():
            raise
    mv = client.create_model_version(name, source, run_id=run_id, tags={k: str(v) for k, v in tags.items()})
    return str(mv.version)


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
