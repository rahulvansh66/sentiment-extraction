"""DVC stage `train`: launch a spot SageMaker training job, tracked end to end in MLflow.

    dvc repro train                                            # fold/hparams from config/config.yaml
    python -m sentiment_extraction.pipelines.train --smoke     # 1 epoch on 2k rows; writes reports/smoke/
    python -m sentiment_extraction.pipelines.train --exp deberta-v3-base [--smoke]
                                                               # config/experiments/<name>.yaml over the base config;
                                                               # writes reports/experiments/<name>/, never registers
    python -m sentiment_extraction.pipelines.train --attach <job>   # re-attach after the launcher died:
                                                               # wait, then finalize MLflow + reports/

Steps: lineage checks -> upload processed data (content-addressed by DVC md5) and code (by git sha) ->
MLflow run with params + lineage tags -> training job (run id in env) -> wait -> final tags -> reports/.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile

import boto3
import yaml

from sentiment_extraction.config import REPO_ROOT, load_config, load_infra
from sentiment_extraction.pipelines import sagemaker as smu
from sentiment_extraction.tracking import lineage as lin
from sentiment_extraction.tracking import mlflow_utils as mu

SMOKE = {"max_train_samples": 2000, "max_val_samples": 1000}
REGISTERED_MODEL = "sentiment-extraction-roberta-qa"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--smoke", action="store_true", help="1 epoch on 2k rows, no model save")
    p.add_argument("--exp", metavar="NAME", help="experiment overlay config/experiments/<NAME>.yaml")
    p.add_argument("--set", action="append", default=[], metavar="sagemaker.KEY=VALUE",
                   help="one-off compute override, e.g. --set sagemaker.instance_type=ml.g5.xlarge (recorded in "
                        "the resolved config and MLflow; only the sagemaker section, so results stay comparable)")
    p.add_argument("--attach", metavar="JOB_NAME", help="wait for / finalize an existing job instead of launching")
    a = p.parse_args(argv)
    if a.attach:
        return attach(a.attach, a.config)

    cli_overrides = parse_compute_overrides(a.set)
    overrides = {**({"train.epochs": 1, "train.save_model": False} if a.smoke else {}), **cli_overrides}
    cfg = load_config(a.config, overrides, a.exp)
    report_dir = report_dir_for(cfg.experiment, a.smoke)

    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    # files on disk must match dvc.lock, otherwise the job would be recorded against the wrong dataset version
    data_md5 = lin.verified_data_md5(cfg.data.processed_dir)
    raw_md5 = lin.verified_data_md5(cfg.data.raw_dir)
    upstream = lin.upstream_preprocess_run(data_md5)

    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")
    mu.load_local_credentials()

    kind = f"{'smoke' if a.smoke else 'train'}-f{'all' if cfg.train.fold == -1 else cfg.train.fold}"
    kind = f"{cfg.experiment}-{kind}" if cfg.experiment else kind
    name = smu.job_name(kind, info["git_sha"])
    data_uri = smu.upload_dir_once(s3, REPO_ROOT / cfg.data.processed_dir, infra.bucket, f"data/processed/{data_md5}")
    code_uri, code_sha = smu.upload_code_once(s3, infra.bucket, info["git_sha"])
    resolved = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/config.resolved.yaml", resolved.encode())
    config_uri = f"s3://{infra.bucket}/runs/{name}/"
    image = cfg.image("gpu")

    lineage_tags = {
        "stage": "smoke" if a.smoke else "train", "sagemaker_job_name": name,
        "experiment": cfg.experiment or "baseline", "backbone": cfg.model.name,
        "cli_overrides": json.dumps(cli_overrides, sort_keys=True) if cli_overrides else "",
        "sagemaker_console": smu.console_url(cfg.project.region, "training", name),
        "data_md5": data_md5, "data_uri": data_uri, "raw_md5": raw_md5,
        "code_uri": code_uri, "code_sha256": code_sha, "config_uri": config_uri,
        "config_hash": lin.config_hash(cfg.to_dict()), "image": image, "image_digest": smu.image_digest(session, image),
        "instance_type": cfg.sagemaker.instance_type, "spot": cfg.sagemaker.use_spot,
        "upstream_preprocess_run_id": upstream.get("mlflow_run_id", ""),
        "upstream_preprocess_job": upstream.get("job_name", ""),
        "mlflow.source.git.commit": info["git_sha"], **info,
    }
    run_id = mu.create_run(cfg.tracking.mlflow_experiment, name,
                           params={**cfg.to_dict(), **({"smoke": SMOKE} if a.smoke else {})},
                           tags=lineage_tags, artifacts={"config.resolved.yaml": resolved})
    print(f"mlflow run {run_id}", flush=True)

    # The model lineage record: shipped to the job (config channel), copied into model.tar.gz by sm_train.py and
    # logged to MLflow. The job appends its runtime environment (GPU, CUDA, full pip freeze).
    lineage = build_lineage(cfg, info, name, run_id, lineage_tags, upstream, SMOKE if a.smoke else None)
    lineage_json = json.dumps(lineage, indent=2)
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/lineage.json", lineage_json.encode())
    mu.log_text(run_id, lineage_json, "lineage/launch.json")
    try:  # Datasets panel; DVC + tags above remain the source of truth
        mu.log_datasets(run_id, {"processed": (data_md5, data_uri)}, context="training")
        raw_source = lin.raw_provenance(cfg.data.raw_dir).get("source", cfg.data.raw_dir)
        mu.log_datasets(run_id, {"raw": (raw_md5, raw_source)}, context="source")
    except Exception as ex:
        print(f"WARNING: mlflow dataset logging skipped: {ex}", flush=True)

    spec = smu.training_job_spec(cfg, infra, name, code_uri, data_uri, config_uri, run_id, info["git_sha"],
                                 SMOKE if a.smoke else None)
    try:
        sm.create_training_job(**spec)
    except Exception:
        mu.finish_run(run_id, "FAILED")
        raise
    print(f"training job {name}\n{lineage_tags['sagemaker_console']}", flush=True)

    finalize(sm, s3, infra.bucket, name, run_id, info["git_sha"], data_md5, report_dir,
             register=not a.smoke and not cfg.experiment)


def parse_compute_overrides(items: list[str]) -> dict:
    """`--set sagemaker.instance_type=ml.g5.xlarge` -> {"sagemaker.instance_type": "ml.g5.xlarge"}. Values are YAML
    (so `false`/`7200` get their types). Only compute settings may be overridden from the command line: anything
    that changes the result belongs in a committed config or experiment overlay."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.startswith("sagemaker.") or key.count(".") != 1:
            raise SystemExit(f"--set {item!r}: expected sagemaker.<key>=<value>")
        out[key] = yaml.safe_load(value)
    return out


def report_dir_for(experiment: str, smoke: bool):
    """reports/{train,smoke}/ for the baseline (DVC outputs); reports/experiments/<name>/{train,smoke}/ otherwise,
    so an experiment never overwrites the baseline's DVC-tracked reports."""
    stage = "smoke" if smoke else "train"
    return REPO_ROOT / "reports" / ("experiments/" + experiment if experiment else "") / stage


def build_lineage(cfg, info: dict, name: str, run_id: str, tags: dict, upstream: dict, smoke: dict | None) -> dict:
    """Everything needed to reproduce or audit the model this job will produce (pure; unit-tested)."""
    return {
        "schema": 1,
        "model": {"name": cfg.model.name, "task": "span extraction (AutoModelForQuestionAnswering)",
                  "fold": cfg.train.fold},
        "run": {"mlflow_run_id": run_id, "mlflow_experiment": cfg.tracking.mlflow_experiment,
                "sagemaker_job_name": name, "stage": tags["stage"]},
        "code": {**{k: info[k] for k in ("git_sha", "git_branch", "git_remote", "git_dirty")},
                 "code_uri": tags["code_uri"], "code_sha256": tags["code_sha256"], "config_hash": tags["config_hash"]},
        "data": {"processed_md5": tags["data_md5"], "processed_uri": tags["data_uri"], "raw_md5": tags["raw_md5"],
                 "raw_provenance": lin.raw_provenance(cfg.data.raw_dir), "upstream_preprocess": upstream},
        "hyperparameters": {**cfg.to_dict()["train"], **({"smoke": smoke} if smoke else {})},
        "environment": {"image": tags["image"], "image_digest": tags["image_digest"],
                        "instance_type": tags["instance_type"], "spot": tags["spot"],
                        "requirements": (REPO_ROOT / "requirements" / "sagemaker.txt").read_text(encoding="utf-8")},
    }


def register_model(run_id: str, model_uri: str, metrics: dict, tags: dict) -> str:
    """Register model.tar.gz as a new version in the MLflow Model Registry (source = the S3 object, linked to the
    run). Returns the version number, or "" if registration is not possible (never fatal)."""
    try:
        version = mu.register_model_version(REGISTERED_MODEL, model_uri, run_id, {
            **tags, **{k: metrics[k] for k in ("best_val_jaccard", "test_jaccard") if k in metrics}})
        print(f"registered model {REGISTERED_MODEL} v{version}", flush=True)
        return version
    except Exception as ex:
        print(f"WARNING: model registration skipped: {ex}", flush=True)
        return ""


def model_identity(s3, bucket: str, model_uri: str) -> dict:
    """Pin the exact model object. The bucket is versioned, so (uri, VersionId) stays valid even if the key is
    ever overwritten; the ETag detects a modified copy. Returns {} if there is no model object: SageMaker reports
    a model URI even when /opt/ml/model was empty (train.save_model: false, e.g. smoke runs) and uploads nothing."""
    key = model_uri.split(f"s3://{bucket}/", 1)[1]
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except s3.exceptions.ClientError as ex:
        if ex.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return {}
        raise
    return {"model_s3_version_id": head.get("VersionId", ""), "model_etag": head["ETag"].strip('"'),
            "model_bytes": head["ContentLength"]}


def finalize(sm, s3, bucket: str, name: str, run_id: str, git_sha: str, data_md5: str, report_dir,
             register: bool = False) -> dict:
    """Wait for the job, close the MLflow run with final tags, and write <report_dir>/{metrics,run}.json.
    Only baseline (non-smoke, non-experiment) runs are registered; an experiment is promoted by moving its overlay
    into config/config.yaml and re-running `dvc repro train`."""
    d = smu.wait_for(lambda: sm.describe_training_job(TrainingJobName=name), "TrainingJobStatus", poll_s=60)
    status = d["TrainingJobStatus"]
    train_s, bill_s = d.get("TrainingTimeInSeconds", 0), d.get("BillableTimeInSeconds", 0)
    final = {
        "sagemaker_status": status, "training_seconds": train_s, "billable_seconds": bill_s,
        "spot_savings_pct": round(100 * (1 - bill_s / train_s), 1) if train_s else 0,
        "model_uri": d.get("ModelArtifacts", {}).get("S3ModelArtifacts", ""),
        "output_uri": f"s3://{bucket}/output/{name}/output/output.tar.gz",
    }
    identity = {}
    if status == "Completed" and final["model_uri"]:
        identity = model_identity(s3, bucket, final["model_uri"])
        if not identity:  # no model was saved: don't record a URI that points at nothing
            final["model_uri"] = ""
    if status != "Completed":
        final["failure_reason"] = d.get("FailureReason", "")
    mu.set_tags(run_id, final)
    # also as metrics, so cost/time can be sorted and compared across runs
    mu.log_metrics(run_id, {"job_training_seconds": train_s, "job_billable_seconds": bill_s,
                            "job_spot_savings_pct": final["spot_savings_pct"],
                            "job_spot_interruptions": sum(1 for t in d.get("SecondaryStatusTransitions", [])
                                                          if t.get("Status") == "Interrupted")})
    mu.finish_run(run_id, "FINISHED" if status == "Completed" else "FAILED")
    if status != "Completed":
        raise SystemExit(f"training job {status}: {d.get('FailureReason', '')}")

    # metrics.json from the job output -> reports/ (git-tracked, DVC metrics)
    obj = s3.get_object(Bucket=bucket, Key=f"output/{name}/output/output.tar.gz")["Body"].read()
    with tarfile.open(fileobj=io.BytesIO(obj), mode="r:gz") as tar:
        metrics = json.load(tar.extractfile("metrics.json"))
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if identity:
        if register:
            version = register_model(run_id, final["model_uri"], metrics,
                                     {"git_sha": git_sha, "data_md5": data_md5, **identity})
            if version:
                identity["registered_model"] = f"{REGISTERED_MODEL}/{version}"
        mu.set_tags(run_id, identity)
    run_info = {"mlflow_run_id": run_id, "sagemaker_job_name": name, "git_sha": git_sha,
                "data_md5": data_md5, **final, **identity}
    (report_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    headline = {k: metrics[k] for k in ("best_val_jaccard", "best_train_jaccard", "overfit_gap_jaccard",
                                         "test_jaccard", "test_ensemble_jaccard") if k in metrics}
    print(json.dumps({**headline, **run_info}, indent=2), flush=True)
    return run_info


def attach(name: str, config_path: str) -> dict:
    """Recover lineage from the job itself (tags + input channel), then finalize as the launcher would have."""
    cfg = load_config(config_path)
    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")
    d = sm.describe_training_job(TrainingJobName=name)
    job_tags = {t["Key"]: t["Value"] for t in sm.list_tags(ResourceArn=d["TrainingJobArn"])["Tags"]}
    train_uri = next(c["DataSource"]["S3DataSource"]["S3Uri"] for c in d["InputDataConfig"] if c["ChannelName"] == "train")
    data_md5 = train_uri.rstrip("/").rsplit("/", 1)[-1]
    smoke = "max_train_samples" in d.get("HyperParameters", {})
    experiment = job_tags.get("Experiment", "")
    mu.load_local_credentials()
    print(f"attached to {name} (mlflow run {job_tags['MlflowRunId']}, git {job_tags['GitSha'][:8]}, "
          f"experiment {experiment or 'baseline'})", flush=True)
    return finalize(sm, s3, infra.bucket, name, job_tags["MlflowRunId"], job_tags["GitSha"], data_md5,
                    report_dir_for(experiment, smoke), register=not smoke and not experiment)

if __name__ == "__main__":
    main()
