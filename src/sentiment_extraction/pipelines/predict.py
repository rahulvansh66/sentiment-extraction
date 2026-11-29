"""DVC stage `predict`: the chosen finished model (fold ensemble) on data/processed/inference.csv -> submission.csv.

    dvc repro predict                                                  # model of the latest training (reports/train/)
    python -m sentiment_extraction.pipelines.predict --model-run-id <mlflow run id>   # any earlier training run

Inference is separate from training so that experiments never pay for it, the submission always comes from a
model you chose, and predictions can be regenerated without retraining.

Steps: lineage checks -> confirm the model object in S3 is exactly the one training recorded (ETag + version) ->
upload data/code (content-addressed, once) -> MLflow run linked to the training run -> CPU Processing job ->
verify: the same model re-scores the labelled holdout and must reproduce training's test_ensemble_jaccard ->
reports/predict/{submission.csv, summary.json, run.json}.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import boto3
import yaml

from sentiment_extraction.config import REPO_ROOT, load_config, load_infra
from sentiment_extraction.evaluation.submission import SUBMISSION_FILE
from sentiment_extraction.pipelines import sagemaker as smu
from sentiment_extraction.tracking import lineage as lin
from sentiment_extraction.tracking import mlflow_utils as mu

TRAIN_REPORT = REPO_ROOT / "reports" / "train"
REPORT_DIR = REPO_ROOT / "reports" / "predict"
MODEL_KEYS = ("model_uri", "model_etag", "model_s3_version_id", "mlflow_run_id", "sagemaker_job_name", "git_sha",
              "data_md5")


# ---------------------------------------------------------------- pure helpers (unit-tested)
def model_from_report(run: dict, metrics: dict) -> dict:
    """The model a training report points at, plus the holdout score the predict job must reproduce."""
    if not run.get("model_uri"):
        raise SystemExit("training report has no model_uri (was it a smoke run, or did training fail?)")
    return {**{k: run.get(k, "") for k in MODEL_KEYS}, "expected_test_jaccard": expected_test_score(metrics)}


def expected_test_score(metrics: dict) -> float | None:
    """Fold-ensemble holdout Jaccard from training; a single-fold run's ensemble is that fold's test_jaccard."""
    if "test_ensemble_jaccard" in metrics:
        return float(metrics["test_ensemble_jaccard"])
    if len(metrics.get("folds", [])) == 1 and "test_jaccard" in metrics:
        return float(metrics["test_jaccard"])
    return None


def check_model_unchanged(head: dict, model: dict) -> None:
    """Processing inputs read the current S3 object; refuse if it is not the object training recorded."""
    etag = head["ETag"].strip('"')
    if model.get("model_etag") and etag != model["model_etag"]:
        raise SystemExit(f"model object changed since training: ETag {etag} != recorded {model['model_etag']}")
    if model.get("model_s3_version_id") and head.get("VersionId") != model["model_s3_version_id"]:
        raise SystemExit(f"model object was overwritten since training: version {head.get('VersionId')} "
                         f"!= recorded {model['model_s3_version_id']}")


def verify(summary: dict, expected: float | None, tolerance: float) -> dict:
    """Compare the predict job's holdout score with training's. Same model + same decoding -> same number, up to
    fp32-on-CPU vs fp16-on-GPU noise. A larger gap means the wrong model, data or decoding."""
    got = summary.get("metrics", {}).get("verify_test_ensemble_jaccard")
    if got is None or expected is None:
        return {"verified": False, "reason": "no holdout score to compare (verify_on_test off, no test.csv, "
                                             "or the training run has no test metrics)"}
    diff = abs(got - expected)
    return {"verified": diff <= tolerance, "verify_test_ensemble_jaccard": got,
            "expected_test_ensemble_jaccard": expected, "verify_abs_diff": diff, "verify_tolerance": tolerance}


# ---------------------------------------------------------------- model resolution
def model_from_mlflow(run_id: str) -> dict:
    from mlflow.tracking import MlflowClient

    r = MlflowClient().get_run(run_id)
    tags, metrics = r.data.tags, r.data.metrics
    run = {**{k: tags.get(k, "") for k in MODEL_KEYS}, "mlflow_run_id": run_id,
           "sagemaker_job_name": tags.get("sagemaker_job_name", ""), "data_md5": tags.get("data_md5", "")}
    m = {k: v for k, v in metrics.items() if k in ("test_ensemble_jaccard", "test_jaccard")}
    if "test_jaccard" in m and "test_ensemble_jaccard" not in m and tags.get("stage") == "train":
        m["folds"] = [0]  # no ensemble metric -> single-fold run
    return model_from_report(run, m)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model-run-id", help="MLflow run id of a finished training run (default: reports/train/)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)

    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    data_md5 = lin.verified_data_md5(cfg.data.processed_dir)
    mu.load_local_credentials()
    if a.model_run_id:
        model = model_from_mlflow(a.model_run_id)
    else:
        model = model_from_report(json.loads((TRAIN_REPORT / "run.json").read_text(encoding="utf-8")),
                                  json.loads((TRAIN_REPORT / "metrics.json").read_text(encoding="utf-8")))
    if model["data_md5"] and model["data_md5"] != data_md5:
        print(f"WARNING: model trained on data {model['data_md5']}, predicting on {data_md5}", flush=True)

    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")
    key = model["model_uri"].split(f"s3://{infra.bucket}/", 1)[1]
    check_model_unchanged(s3.head_object(Bucket=infra.bucket, Key=key), model)

    name = smu.job_name("predict", info["git_sha"])
    data_uri = smu.upload_dir_once(s3, REPO_ROOT / cfg.data.processed_dir, infra.bucket, f"data/processed/{data_md5}")
    code_uri, code_sha = smu.upload_code_once(s3, infra.bucket, info["git_sha"])
    resolved = yaml.safe_dump(cfg.to_dict(), sort_keys=False)
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/config.resolved.yaml", resolved.encode())
    config_uri = f"s3://{infra.bucket}/runs/{name}/"
    image = cfg.image("cpu")
    tags = {
        "stage": "predict", "sagemaker_job_name": name,
        "sagemaker_console": smu.console_url(cfg.project.region, "processing", name),
        "model_uri": model["model_uri"], "model_etag": model["model_etag"],
        "model_s3_version_id": model["model_s3_version_id"], "model_run_id": model["mlflow_run_id"],
        "model_training_job": model["sagemaker_job_name"], "model_git_sha": model["git_sha"],
        "model_data_md5": model["data_md5"], "data_md5": data_md5, "data_uri": data_uri,
        "code_uri": code_uri, "code_sha256": code_sha, "config_uri": config_uri,
        "image": image, "image_digest": smu.image_digest(session, image),
        "instance_type": cfg.predict.instance_type, "mlflow.source.git.commit": info["git_sha"], **info,
    }
    run_id = mu.create_run(cfg.tracking.mlflow_experiment, name, params={"predict": cfg.to_dict()["predict"]},
                           tags=tags, artifacts={"config.resolved.yaml": resolved})
    print(f"mlflow run {run_id}\nmodel {model['model_uri']} (training run {model['mlflow_run_id']})", flush=True)

    spec = smu.predict_job_spec(cfg, infra, name, code_uri, model["model_uri"], data_uri, config_uri,
                                info["git_sha"], model["mlflow_run_id"])
    try:
        sm.create_processing_job(**spec)
    except Exception:
        mu.finish_run(run_id, "FAILED")
        raise
    print(f"processing job {name}\n{tags['sagemaker_console']}", flush=True)
    d = smu.wait_for(lambda: sm.describe_processing_job(ProcessingJobName=name), "ProcessingJobStatus")
    if d["ProcessingJobStatus"] != "Completed":
        mu.set_tags(run_id, {"sagemaker_status": d["ProcessingJobStatus"], "failure_reason": d.get("FailureReason", "")})
        mu.finish_run(run_id, "FAILED")
        raise SystemExit(f"predict job {d['ProcessingJobStatus']}: {d.get('FailureReason', '')}")

    with tempfile.TemporaryDirectory() as tmp:
        smu.download_prefix(s3, infra.bucket, f"processing/{name}/output", Path(tmp))
        summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
        submission = (Path(tmp) / SUBMISSION_FILE).read_bytes()
    check = verify(summary, model["expected_test_jaccard"], cfg.predict.verify_tolerance)
    output_uri = f"s3://{infra.bucket}/processing/{name}/output/"
    mu.log_metrics(run_id, {k: v for k, v in {**summary.get("metrics", {}), **check,
                                                "predict_seconds": summary.get("predict_seconds"),
                                                "submission_rows": summary.get("submission_rows")}.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
    mu.log_text(run_id, json.dumps(summary, indent=2), "outputs/summary.json")
    mu.log_text(run_id, submission.decode("utf-8"), f"outputs/{SUBMISSION_FILE}")
    mu.set_tags(run_id, {"sagemaker_status": "Completed", "output_uri": output_uri, "verified": check["verified"]})
    if not check["verified"] and "verify_abs_diff" in check:
        mu.finish_run(run_id, "FAILED")
        raise SystemExit(f"verification failed: holdout {check['verify_test_ensemble_jaccard']:.5f} vs training "
                         f"{check['expected_test_ensemble_jaccard']:.5f} (tolerance {check['verify_tolerance']}); "
                         f"submission NOT written to reports/. Outputs: {output_uri}")
    mu.finish_run(run_id, "FINISHED")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / SUBMISSION_FILE).write_bytes(submission)
    (REPORT_DIR / "summary.json").write_text(json.dumps({**summary, **check}, indent=2) + "\n", encoding="utf-8")
    run_info = {"mlflow_run_id": run_id, "sagemaker_job_name": name, "git_sha": info["git_sha"], "data_md5": data_md5,
                "output_uri": output_uri, "model": {k: model[k] for k in MODEL_KEYS}, **check}
    (REPORT_DIR / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
