"""SageMaker plumbing shared by the pipeline stages: S3 layout, code packaging, job specs, waiting.

S3 layout (bucket from Terraform):
    code/<git_sha>/sourcedir.tar.gz          immutable per commit, deterministic bytes (sha256 in metadata)
    data/raw/<dvc_md5>/...                   immutable, content-addressed
    data/processed/<dvc_md5>/...
    runs/<job_name>/config.resolved.yaml     exact config each job ran with
    runs/<job_name>/lineage.json             data/code/env lineage; training copies it into model.tar.gz
    processing/<job_name>/output/            Processing job outputs (preprocess: data/processed; predict: submission)
    output/<job_name>/                       Training model.tar.gz + output.tar.gz
    checkpoints/<job_name>/                  spot checkpoints (expire after 14 days)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path

from sentiment_extraction.config import REPO_ROOT, Config, Infra

NUM = r"(-?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"  # signed: overfit_gap_jaccard can be negative
_SPLIT_METRICS = ["jaccard", "jaccard_pos", "jaccard_neg", "jaccard_neu", "jaccard_posneg", "exact"]
# Every name the trainer prints (SageMaker allows 40). The `\b` anchor stops e.g. `val_jaccard_pos=` from also
# matching inside `best_val_jaccard_pos=` on the run-level summary line.
TRAIN_METRIC_NAMES = [
    "epoch", "train_loss", "lr", "grad_norm", "samples_per_s", "gpu_mem_gb", "epoch_time_s",
    "val_loss", *[f"val_{m}" for m in _SPLIT_METRICS],
    "train_eval_loss", *[f"train_{m}" for m in _SPLIT_METRICS],
    "test_loss", *[f"test_{m}" for m in _SPLIT_METRICS],
    "test_ensemble_jaccard",
    "best_val_jaccard",       # AMT objective (last value printed = run-level summary)
    "best_train_jaccard", "overfit_gap_jaccard",
]
TRAIN_METRICS = [{"Name": n, "Regex": rf"\b{n}={NUM}"} for n in TRAIN_METRIC_NAMES]
PROC = "/opt/ml/processing"


# ---------------------------------------------------------------- packaging & S3
def _source_files() -> list[tuple[Path, str]]:
    pkg = REPO_ROOT / "src" / "sentiment_extraction"
    files = [(f, f.name) for f in sorted((REPO_ROOT / "entrypoints").glob("*.py"))]
    files += [(f, f"sentiment_extraction/{f.relative_to(pkg).as_posix()}") for f in sorted(pkg.rglob("*.py"))]
    files.append((REPO_ROOT / "requirements" / "sagemaker.txt", "requirements.txt"))
    return files


def package_source() -> bytes:
    """sourcedir.tar.gz: entrypoints at the root, the package, and requirements.txt (auto-installed by the DLC).

    Deterministic: fixed mtimes/owners/modes, LF line endings (Windows checkouts may have CRLF) and a gzip header
    without a timestamp. The same commit therefore always gives the same bytes and the same `code_sha256`, no
    matter which machine or OS packaged it.
    """
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path, arcname in _source_files():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(arcname)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), compresslevel=9, mtime=0)


def code_sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def upload_code_once(s3, bucket: str, git_sha: str) -> tuple[str, str]:
    """Upload code/<git_sha>/sourcedir.tar.gz once; never overwrite it. Returns (s3 uri, sha256).

    If the object already exists, its recorded sha256 must equal this package's: a mismatch means the same commit
    produced different code (e.g. a packaging bug), which would silently break code lineage.
    """
    body = package_source()
    digest = code_sha256(body)
    key = f"code/{git_sha}/sourcedir.tar.gz"
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        existing = head.get("Metadata", {}).get("sha256")
        if existing and existing != digest:
            raise SystemExit(f"s3://{bucket}/{key} exists with sha256 {existing}, but this commit packages to {digest}")
        if existing:
            return f"s3://{bucket}/{key}", digest
    except s3.exceptions.ClientError as ex:
        if ex.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
            raise
    s3.put_object(Bucket=bucket, Key=key, Body=body, Metadata={"sha256": digest, "git_sha": git_sha})
    return f"s3://{bucket}/{key}", digest


def s3_exists(s3, bucket: str, prefix: str) -> bool:
    return s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("KeyCount", 0) > 0


def upload_dir_once(s3, local_dir: Path, bucket: str, prefix: str) -> str:
    """Upload a directory to an immutable prefix unless it is already there. Returns the s3:// URI."""
    prefix = prefix.rstrip("/") + "/"
    if not s3_exists(s3, bucket, prefix):
        for f in sorted(p for p in Path(local_dir).rglob("*") if p.is_file()):
            s3.upload_file(str(f), bucket, prefix + f.relative_to(local_dir).as_posix())
    return f"s3://{bucket}/{prefix}"


def put_bytes(s3, bucket: str, key: str, body: bytes) -> str:
    s3.put_object(Bucket=bucket, Key=key, Body=body)
    return f"s3://{bucket}/{key}"


def download_prefix(s3, bucket: str, prefix: str, local_dir: Path) -> list[Path]:
    prefix = prefix.rstrip("/") + "/"
    out = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            dest = Path(local_dir) / obj["Key"][len(prefix):]
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(dest))
            out.append(dest)
    return out


def image_digest(session, image_uri: str) -> str:
    """sha256 digest of a pinned DLC tag (recorded so the exact image can be pulled later)."""
    registry, rest = image_uri.split(".dkr.ecr.", 1)
    repo_tag = rest.split("/", 1)[1]
    repo, tag = repo_tag.rsplit(":", 1)
    region = rest.split(".", 1)[0]
    ecr = session.client("ecr", region_name=region)
    d = ecr.describe_images(registryId=registry, repositoryName=repo, imageIds=[{"imageTag": tag}])
    return d["imageDetails"][0]["imageDigest"]


def job_name(kind: str, git_sha: str) -> str:
    return f"se-{kind}-{git_sha[:8]}-{time.strftime('%Y%m%d-%H%M%S')}"


def tags(cfg: Config, extra: dict) -> list[dict]:
    base = {"Project": cfg.project.name, "Environment": cfg.project.env, **extra}
    return [{"Key": k, "Value": str(v)[:256]} for k, v in base.items()]


# ---------------------------------------------------------------- job specs (pure; validated offline in tests)
# Note: SageMaker limits each Environment value to 256 chars, so structured metadata travels as files in the
# `config` input (runs/<job_name>/), never as env vars.
def _s3_in(input_name: str, uri: str, local: str) -> dict:
    return {"InputName": input_name, "S3Input": {"S3Uri": uri, "LocalPath": local, "S3DataType": "S3Prefix",
                                                 "S3InputMode": "File", "S3DataDistributionType": "FullyReplicated"}}


def _shell(entrypoint: str) -> str:
    return ("set -e; cd /opt/ml/processing/input/code && tar -xzf sourcedir.tar.gz && "
            f"pip install --quiet --disable-pip-version-check -r requirements.txt && python {entrypoint}")


def processing_job_spec(cfg: Config, infra: Infra, name: str, code_uri: str, raw_uri: str, config_uri: str,
                        lineage: dict) -> dict:
    p = cfg.preprocess
    return {
        "ProcessingJobName": name,
        "RoleArn": infra.role_arn,
        "AppSpecification": {"ImageUri": cfg.image("cpu"),
                             "ContainerEntrypoint": ["bash", "-c", _shell("sm_preprocess.py")]},
        "ProcessingInputs": [
            _s3_in("code", code_uri, f"{PROC}/input/code"),
            _s3_in("raw", raw_uri, f"{PROC}/input/raw"),
            _s3_in("config", config_uri, f"{PROC}/input/config"),
        ],
        "ProcessingOutputConfig": {"Outputs": [{
            "OutputName": "processed",
            "S3Output": {"S3Uri": f"s3://{infra.bucket}/processing/{name}/output", "LocalPath": f"{PROC}/output",
                         "S3UploadMode": "EndOfJob"},
        }]},
        "ProcessingResources": {"ClusterConfig": {"InstanceCount": 1, "InstanceType": p.instance_type,
                                                  "VolumeSizeInGB": p.volume_size_gb}},
        "StoppingCondition": {"MaxRuntimeInSeconds": p.max_runtime_s},
        "Tags": tags(cfg, {"GitSha": lineage.get("git_sha", ""), "Stage": "preprocess"}),
    }


def predict_job_spec(cfg: Config, infra: Infra, name: str, code_uri: str, model_uri: str, data_uri: str,
                     config_uri: str, git_sha: str, model_run_id: str) -> dict:
    """CPU Processing job: model.tar.gz (one S3 object, so the prefix input fetches exactly it) + data -> submission."""
    p = cfg.predict
    if not model_uri.endswith("/model.tar.gz"):
        raise ValueError(f"model_uri must point at a model.tar.gz object, got {model_uri}")
    return {
        "ProcessingJobName": name,
        "RoleArn": infra.role_arn,
        "AppSpecification": {"ImageUri": cfg.image("cpu"),
                             "ContainerEntrypoint": ["bash", "-c", _shell("sm_predict.py")]},
        "ProcessingInputs": [
            _s3_in("code", code_uri, f"{PROC}/input/code"),
            _s3_in("model", model_uri, f"{PROC}/input/model"),
            _s3_in("data", data_uri, f"{PROC}/input/data"),
            _s3_in("config", config_uri, f"{PROC}/input/config"),
        ],
        "ProcessingOutputConfig": {"Outputs": [{
            "OutputName": "predictions",
            "S3Output": {"S3Uri": f"s3://{infra.bucket}/processing/{name}/output", "LocalPath": f"{PROC}/output",
                         "S3UploadMode": "EndOfJob"},
        }]},
        "ProcessingResources": {"ClusterConfig": {"InstanceCount": 1, "InstanceType": p.instance_type,
                                                  "VolumeSizeInGB": p.volume_size_gb}},
        "StoppingCondition": {"MaxRuntimeInSeconds": p.max_runtime_s},
        "Tags": tags(cfg, {"GitSha": git_sha, "ModelRunId": model_run_id, "Stage": "predict"}),
    }


def training_job_spec(cfg: Config, infra: Infra, name: str, code_uri: str, data_uri: str, config_uri: str,
                      mlflow_run_id: str, git_sha: str, smoke: dict | None = None) -> dict:
    sm = cfg.sagemaker
    n_folds = cfg.data.n_folds if cfg.train.fold == -1 else 1
    runtime = sm.max_runtime_s * n_folds
    hp = {"sagemaker_program": "sm_train.py", "sagemaker_submit_directory": code_uri,
          "sagemaker_region": cfg.project.region, **(smoke or {})}

    def channel(ch, uri):
        return {"ChannelName": ch, "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": uri, "S3DataDistributionType": "FullyReplicated"}}}

    return {
        "TrainingJobName": name,
        "RoleArn": infra.role_arn,
        "AlgorithmSpecification": {"TrainingImage": cfg.image("gpu"), "TrainingInputMode": "File",
                                   "MetricDefinitions": TRAIN_METRICS, "EnableSageMakerMetricsTimeSeries": True},
        "HyperParameters": {k: json.dumps(v) for k, v in hp.items()},
        "InputDataConfig": [channel("train", data_uri), channel("config", config_uri)],
        "OutputDataConfig": {"S3OutputPath": f"s3://{infra.bucket}/output"},
        "ResourceConfig": {"InstanceType": sm.instance_type, "InstanceCount": 1, "VolumeSizeInGB": sm.volume_size_gb},
        # MaxWaitTimeInSeconds is only valid (and required) for spot; on-demand jobs are capped by runtime alone
        "StoppingCondition": {"MaxRuntimeInSeconds": runtime,
                              **({"MaxWaitTimeInSeconds": runtime + (sm.max_wait_s - sm.max_runtime_s)}
                                 if sm.use_spot else {})},
        "EnableManagedSpotTraining": sm.use_spot,
        "CheckpointConfig": {"S3Uri": f"s3://{infra.bucket}/checkpoints/{name}", "LocalPath": "/opt/ml/checkpoints"},
        "Environment": {"MLFLOW_RUN_ID": mlflow_run_id, "MLFLOW_SECRET_ARN": infra.secret_arn,
                        "SE_REGION": cfg.project.region},
        "Tags": tags(cfg, {"GitSha": git_sha, "MlflowRunId": mlflow_run_id, "Stage": "train",
                           **({"Experiment": cfg.experiment} if cfg.experiment else {})}),
    }


# ---------------------------------------------------------------- waiting
def wait_for(describe, status_key: str, poll_s: int = 30) -> dict:
    """Poll a Describe* call, printing status transitions, until a terminal state."""
    last = None
    while True:
        d = describe()
        status = d[status_key]
        secondary = d.get("SecondaryStatus", "")
        if (status, secondary) != last:
            print(f"[{time.strftime('%H:%M:%S')}] {status} {secondary}".rstrip(), flush=True)
            last = (status, secondary)
        if status in ("Completed", "Failed", "Stopped"):
            return d
        time.sleep(poll_s)


def console_url(region: str, kind: str, name: str) -> str:
    path = {"training": "jobs", "processing": "processing-jobs"}[kind]
    return f"https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/{path}/{name}"
