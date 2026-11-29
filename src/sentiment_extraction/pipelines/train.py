"""DVC stage `train`: launch a spot SageMaker training job, tracked end to end in MLflow.

    dvc repro train                                            # fold/hparams from config/config.yaml
    python -m sentiment_extraction.pipelines.train --smoke     # 1 epoch on 2k rows; writes reports/smoke/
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


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--smoke", action="store_true", help="1 epoch on 2k rows, no model save")
    p.add_argument("--attach", metavar="JOB_NAME", help="wait for / finalize an existing job instead of launching")
    a = p.parse_args(argv)
    if a.attach:
        return attach(a.attach, a.config)

    overrides = {"train.epochs": 1, "train.save_model": False} if a.smoke else None
    cfg = load_config(a.config, overrides)
    report_dir = REPO_ROOT / "reports" / ("smoke" if a.smoke else "train")

    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    data_md5 = lin.dvc_out_md5(cfg.data.processed_dir)
    if not data_md5:
        raise SystemExit(f"{cfg.data.processed_dir} has no DVC hash; run `dvc repro preprocess` first")

    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")
    mu.load_local_credentials()

    kind = f"{'smoke' if a.smoke else 'train'}-f{'all' if cfg.train.fold == -1 else cfg.train.fold}"
    name = smu.job_name(kind, info["git_sha"])
    data_uri = smu.upload_dir_once(s3, REPO_ROOT / cfg.data.processed_dir, infra.bucket, f"data/processed/{data_md5}")
    code_uri = smu.put_bytes(s3, infra.bucket, f"code/{info['git_sha']}/sourcedir.tar.gz", smu.package_source())
    resolved = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/config.resolved.yaml", resolved.encode())
    config_uri = f"s3://{infra.bucket}/runs/{name}/"
    image = cfg.image("gpu")

    lineage_tags = {
        "stage": "smoke" if a.smoke else "train", "sagemaker_job_name": name,
        "sagemaker_console": smu.console_url(cfg.project.region, "training", name),
        "data_md5": data_md5, "data_uri": data_uri, "code_uri": code_uri, "config_uri": config_uri,
        "config_hash": lin.config_hash(cfg.to_dict()), "image": image, "image_digest": smu.image_digest(session, image),
        "instance_type": cfg.sagemaker.instance_type, "spot": cfg.sagemaker.use_spot,
        "mlflow.source.git.commit": info["git_sha"], **info,
    }
    run_id = mu.create_run(cfg.tracking.mlflow_experiment, name,
                           params={**cfg.to_dict(), **({"smoke": SMOKE} if a.smoke else {})},
                           tags=lineage_tags, artifacts={"config.resolved.yaml": resolved})
    print(f"mlflow run {run_id}", flush=True)

    spec = smu.training_job_spec(cfg, infra, name, code_uri, data_uri, config_uri, run_id, info["git_sha"],
                                 SMOKE if a.smoke else None)
    try:
        sm.create_training_job(**spec)
    except Exception:
        mu.finish_run(run_id, "FAILED")
        raise
    print(f"training job {name}\n{lineage_tags['sagemaker_console']}", flush=True)

    finalize(sm, s3, infra.bucket, name, run_id, info["git_sha"], data_md5, report_dir)


def finalize(sm, s3, bucket: str, name: str, run_id: str, git_sha: str, data_md5: str, report_dir) -> dict:
    """Wait for the job, close the MLflow run with final tags, and write reports/<stage>/{metrics,run}.json."""
    d = smu.wait_for(lambda: sm.describe_training_job(TrainingJobName=name), "TrainingJobStatus", poll_s=60)
    status = d["TrainingJobStatus"]
    train_s, bill_s = d.get("TrainingTimeInSeconds", 0), d.get("BillableTimeInSeconds", 0)
    final = {
        "sagemaker_status": status, "training_seconds": train_s, "billable_seconds": bill_s,
        "spot_savings_pct": round(100 * (1 - bill_s / train_s), 1) if train_s else 0,
        "model_uri": d.get("ModelArtifacts", {}).get("S3ModelArtifacts", ""),
        "output_uri": f"s3://{bucket}/output/{name}/output/output.tar.gz",
    }
    if status != "Completed":
        final["failure_reason"] = d.get("FailureReason", "")
    mu.set_tags(run_id, final)
    mu.finish_run(run_id, "FINISHED" if status == "Completed" else "FAILED")
    if status != "Completed":
        raise SystemExit(f"training job {status}: {d.get('FailureReason', '')}")

    # metrics.json from the job output -> reports/ (git-tracked, DVC metrics)
    obj = s3.get_object(Bucket=bucket, Key=f"output/{name}/output/output.tar.gz")["Body"].read()
    with tarfile.open(fileobj=io.BytesIO(obj), mode="r:gz") as tar:
        metrics = json.load(tar.extractfile("metrics.json"))
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    run_info = {"mlflow_run_id": run_id, "sagemaker_job_name": name, "git_sha": git_sha,
                "data_md5": data_md5, **final}
    (report_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best_val_jaccard": metrics["best_val_jaccard"], **run_info}, indent=2), flush=True)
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
    mu.load_local_credentials()
    print(f"attached to {name} (mlflow run {job_tags['MlflowRunId']}, git {job_tags['GitSha'][:8]})", flush=True)
    return finalize(sm, s3, infra.bucket, name, job_tags["MlflowRunId"], job_tags["GitSha"], data_md5,
                    REPO_ROOT / "reports" / ("smoke" if smoke else "train"))

if __name__ == "__main__":
    main()
