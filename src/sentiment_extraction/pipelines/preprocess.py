"""DVC stage `preprocess`: raw CSVs -> data/processed, tracked in DVC and MLflow.

    dvc repro preprocess                                                    # runner from config (default: local)
    python -m sentiment_extraction.pipelines.preprocess --runner sagemaker  # same code as a Processing job

The data is small (~31k tweets) and only the tokenizer is needed (no model, no GPU), so it runs locally in under a
minute at no compute cost. The SageMaker runner runs the identical code in the AWS PyTorch CPU container ($0.05/h,
plus ~5 min of startup). Use it when the data outgrows a laptop. Both runners write byte-identical outputs, so
switching runner never invalidates the data or retraining downstream.

Tracking for every run: reports/preprocess/run.json (git), an MLflow run, and a CloudWatch log stream. Local runs
stream to `tracking.cloudwatch_log_group`; SageMaker jobs log to /aws/sagemaker/ProcessingJobs.
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import shutil
import time

import yaml

from sentiment_extraction.config import REPO_ROOT, load_config, load_infra
from sentiment_extraction.tracking import lineage as lin
from sentiment_extraction.tracking.cloudwatch import cloudwatch_tee


def _common_lineage(cfg, info: dict, runner: str, name: str) -> dict:
    raw_md5 = lin.verified_data_md5(cfg.data.raw_dir)  # files on disk must match raw.dvc
    return {"runner": runner, "job_name": name, "raw_md5": raw_md5,
            "raw_provenance": lin.raw_provenance(cfg.data.raw_dir),
            "config_hash": lin.config_hash(cfg.to_dict()),
            **{k: info[k] for k in ("git_sha", "git_branch", "git_remote", "git_dirty")}}


def _record_outputs(lineage: dict, out_dir) -> None:
    """Hash of the data this run produced (DVC-compatible: equals dvc.lock after `dvc repro`), plus per-file md5s.
    This is what lets a training run's data_md5 be traced back to this preprocessing run."""
    lineage["output_md5"] = lin.dvc_dir_md5(out_dir)
    lineage["output_files"] = {e["relpath"]: e["md5"] for e in lin.dvc_dir_entries(out_dir)}


def run_local(cfg) -> None:
    from sentiment_extraction.data.preprocess import PreprocessSettings, run

    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    name = f"se-preprocess-local-{info['git_sha'][:8]}-{time.strftime('%Y%m%d-%H%M%S')}"
    lineage = _common_lineage(cfg, info, "local", name)
    lineage["package_versions"] = {p: md.version(p) for p in ("transformers", "tokenizers", "pandas", "scikit-learn")}

    settings = PreprocessSettings.from_config(cfg)
    out_dir = REPO_ROOT / cfg.data.processed_dir
    with cloudwatch_tee(cfg.tracking.cloudwatch_log_group, name, cfg.project.region) as log_url:
        lineage.update({"cloudwatch_log_group": cfg.tracking.cloudwatch_log_group, "cloudwatch_log_stream": name,
                        "cloudwatch_url": log_url or ""})
        print(f"run {name} | git {info['git_sha'][:8]} | raw md5 {lineage['raw_md5']}", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        run(str(REPO_ROOT / cfg.data.raw_dir), str(out_dir), cfg.data.train_file, cfg.data.inference_file, settings)
        _record_outputs(lineage, out_dir)
        lineage["mlflow_run_id"] = _log_mlflow(cfg, name, lineage, out_dir)
        _write_report(lineage)
    if log_url:
        print(f"logs: {log_url}", flush=True)


def run_sagemaker(cfg) -> None:
    import boto3

    from sentiment_extraction.pipelines import sagemaker as smu

    info = lin.git_info()
    if cfg.tracking.require_clean_git:
        lin.assert_reproducible(info)
    session = boto3.Session(region_name=cfg.project.region)
    infra = load_infra(cfg, session)
    s3, sm = session.client("s3"), session.client("sagemaker")

    name = smu.job_name("preprocess", info["git_sha"])
    lineage = _common_lineage(cfg, info, "sagemaker-processing", name)
    raw_uri = smu.upload_dir_once(s3, REPO_ROOT / cfg.data.raw_dir, infra.bucket, f"data/raw/{lineage['raw_md5']}")
    code_uri, code_sha = smu.upload_code_once(s3, infra.bucket, info["git_sha"])
    smu.put_bytes(s3, infra.bucket, f"runs/{name}/config.resolved.yaml",
                  yaml.safe_dump(cfg.to_dict(), sort_keys=False).encode())
    config_uri = f"s3://{infra.bucket}/runs/{name}/"
    lineage.update({"raw_uri": raw_uri, "code_uri": code_uri, "code_sha256": code_sha, "image": cfg.image("cpu"),
                    "image_digest": smu.image_digest(session, cfg.image("cpu"))})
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
    lineage.update({"cloudwatch_log_group": "/aws/sagemaker/ProcessingJobs", "cloudwatch_log_stream": f"{name}/*"})
    _record_outputs(lineage, out_dir)
    lineage["mlflow_run_id"] = _log_mlflow(cfg, name, lineage, out_dir)
    _write_report(lineage)


def _log_mlflow(cfg, name, lineage, out_dir) -> str:
    """Record the preprocessing run in MLflow too (non-fatal: DVC is the source of truth for the data)."""
    try:
        from mlflow.tracking import MlflowClient

        from sentiment_extraction.tracking import mlflow_utils as mu

        mu.load_local_credentials()
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        tags = {"stage": "preprocess", "mlflow.source.git.commit": lineage["git_sha"],
                **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in lineage.items()}}
        rid = mu.create_run(cfg.tracking.mlflow_experiment, name,
                            params={"data": cfg.to_dict()["data"], "preprocess": cfg.to_dict()["preprocess"]},
                            tags=tags, artifacts={"meta.json": json.dumps(meta, indent=2),
                                                  "lineage.json": json.dumps(lineage, indent=2)})
        # Datasets panel: raw in, processed out (digest = DVC md5, so runs on identical data show the same digest)
        mu.log_datasets(rid, {"raw": (lineage["raw_md5"], lineage["raw_provenance"].get("source", cfg.data.raw_dir))},
                        context="source")
        mu.log_datasets(rid, {"processed": (lineage["output_md5"], cfg.data.processed_dir)}, context="output")
        client = MlflowClient()
        for k, v in meta["stats"].items():
            if isinstance(v, (int, float)):
                client.log_metric(rid, k, float(v))
        client.log_metric(rid, "max_len", float(meta["max_len"]))
        mu.finish_run(rid, "FINISHED")
        print(f"mlflow run {rid}", flush=True)
        return rid
    except Exception as ex:
        print(f"WARNING: mlflow logging skipped: {ex}", flush=True)
        return ""


def _write_report(lineage: dict) -> None:
    """reports/preprocess/run.json: git-tracked record of which run produced the current data/processed."""
    report = REPO_ROOT / "reports" / "preprocess" / "run.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--runner", choices=["local", "sagemaker"], help="override preprocess.runner from the config")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    runner = a.runner or cfg.preprocess.runner
    print(f"preprocess runner: {runner}", flush=True)
    run_local(cfg) if runner == "local" else run_sagemaker(cfg)


if __name__ == "__main__":
    main()
