"""DVC stage `preprocess`: run data preprocessing as a SageMaker Processing job, then pull outputs into data/processed.

    dvc repro preprocess          # normal path (DVC records deps/params/outs in dvc.lock)
    python -m sentiment_extraction.pipelines.preprocess --local   # same code on this machine, no AWS
"""
from __future__ import annotations

import argparse
import json
import shutil

import boto3
import yaml

from sentiment_extraction.config import REPO_ROOT, load_config, load_infra
from sentiment_extraction.pipelines import sagemaker as smu
from sentiment_extraction.tracking import lineage as lin


def run_local(cfg) -> None:
    from sentiment_extraction.data.preprocess import PreprocessSettings, run

    settings = PreprocessSettings(tokenizer_name=cfg.preprocess.tokenizer_name, n_folds=cfg.data.n_folds,
                                  seed=cfg.data.seed, split_punct=cfg.preprocess.split_punct,
                                  fix_mojibake=cfg.preprocess.fix_mojibake,
                                  max_len_multiple=cfg.preprocess.max_len_multiple)
    run(str(REPO_ROOT / cfg.data.raw_dir), str(REPO_ROOT / cfg.data.processed_dir), cfg.data.train_file,
        cfg.data.inference_file, settings, {"runner": "local", **lin.git_info()})


def run_sagemaker(cfg) -> None:
    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")

    raw_md5 = lin.dvc_out_md5(cfg.data.raw_dir)
    if not raw_md5:
        raise SystemExit(f"{cfg.data.raw_dir} is not DVC-tracked")
    name = smu.job_name("preprocess", info["git_sha"])
    raw_uri = smu.upload_dir_once(s3, REPO_ROOT / cfg.data.raw_dir, infra.bucket, f"data/raw/{raw_md5}")
    code_uri = smu.put_bytes(s3, infra.bucket, f"code/{info['git_sha']}/sourcedir.tar.gz", smu.package_source())
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/config.resolved.yaml",
                  yaml.safe_dump(cfg.to_dict(), sort_keys=False).encode())
    config_uri = f"s3://{infra.bucket}/runs/{name}/"

    lineage = {"runner": "sagemaker-processing", "job_name": name, "raw_md5": raw_md5, "raw_uri": raw_uri,
               "code_uri": code_uri, "image": cfg.image("cpu"),
               "image_digest": smu.image_digest(session, cfg.image("cpu")),
               "config_hash": lin.config_hash(cfg.to_dict()),
               **{k: info[k] for k in ("git_sha", "git_branch", "git_remote")}}
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/lineage.json", json.dumps(lineage, indent=2).encode())
    spec = smu.processing_job_spec(cfg, infra, name, code_uri, raw_uri, config_uri, lineage)
    sm.create_processing_job(**spec)
    print(f"processing job {name}\n{smu.console_url(cfg.project.region, 'processing', name)}", flush=True)

    d = smu.wait_for(lambda: sm.describe_processing_job(ProcessingJobName=name), "ProcessingJobStatus")
    if d["ProcessingJobStatus"] != "Completed":
        raise SystemExit(f"processing job {d['ProcessingJobStatus']}: {d.get('FailureReason', '')}")

    out_dir = REPO_ROOT / cfg.data.processed_dir
    shutil.rmtree(out_dir, ignore_errors=True)
    files = smu.download_prefix(s3, infra.bucket, f"processing/{name}/output", out_dir)
    print("downloaded:", [f.name for f in files], flush=True)
    _log_mlflow(cfg, name, lineage, out_dir)


def _log_mlflow(cfg, name, lineage, out_dir) -> None:
    """Record the preprocessing run in MLflow too (non-fatal: DVC + S3 are the source of truth)."""
    try:
        from sentiment_extraction.tracking import mlflow_utils as mu

        mu.load_local_credentials()
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        rid = mu.create_run(cfg.tracking.mlflow_experiment, name,
                            params={"data": cfg.to_dict()["data"], "preprocess": cfg.to_dict()["preprocess"]},
                            tags={"stage": "preprocess", **{k: v for k, v in lineage.items()}},
                            artifacts={"meta.json": json.dumps(meta, indent=2)})
        from mlflow.tracking import MlflowClient
        for k, v in meta["stats"].items():
            if isinstance(v, (int, float)):
                MlflowClient().log_metric(rid, k, float(v))
        MlflowClient().log_metric(rid, "max_len", float(meta["max_len"]))
        mu.finish_run(rid, "FINISHED")
        print(f"mlflow run {rid}", flush=True)
    except Exception as ex:
        print(f"WARNING: mlflow logging skipped: {ex}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--local", action="store_true", help="run on this machine instead of SageMaker Processing")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    run_local(cfg) if a.local else run_sagemaker(cfg)


if __name__ == "__main__":
    main()
