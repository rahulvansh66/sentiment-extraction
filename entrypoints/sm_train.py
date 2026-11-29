"""SageMaker Training entry point (sagemaker_program). Runs inside the PyTorch GPU DLC.

Inputs:  channel `train`  -> processed data (train_folds.csv, test.csv holdout, meta.json)
         channel `config` -> config.resolved.yaml written by the launcher
Env:     MLFLOW_RUN_ID, MLFLOW_SECRET_ARN, SE_REGION (set by the launcher; no credentials)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sentiment_extraction.config import load_config  # noqa: E402
from sentiment_extraction.tracking.lineage import write_model_lineage  # noqa: E402
from sentiment_extraction.tracking.mlflow_utils import JobLogger, load_secret_credentials  # noqa: E402
from sentiment_extraction.training.trainer import run_training  # noqa: E402


def package_versions() -> dict:
    import importlib.metadata as md

    out = {}
    for pkg in ("torch", "transformers", "tokenizers", "numpy", "pandas", "mlflow-skinny"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_train_samples", type=int, default=0)  # smoke runs only
    p.add_argument("--max_val_samples", type=int, default=0)
    args, _ = p.parse_known_args()

    cfg = load_config(os.path.join(os.environ["SM_CHANNEL_CONFIG"], "config.resolved.yaml"))
    run_id = os.environ.get("MLFLOW_RUN_ID")
    if run_id and os.environ.get("MLFLOW_SECRET_ARN"):
        try:
            load_secret_credentials(os.environ["MLFLOW_SECRET_ARN"], os.environ.get("SE_REGION", cfg.project.region))
        except Exception as ex:
            print(f"could not read MLflow secret, tracking disabled: {ex}", flush=True)
            run_id = None
    logger = JobLogger(run_id)
    versions = package_versions()
    print("package_versions:", json.dumps(versions), flush=True)

    output_dir = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")
    summary = run_training(
        cfg.train, cfg.model.name,
        data_dir=os.environ["SM_CHANNEL_TRAIN"],
        model_dir=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
        output_dir=output_dir,
        checkpoint_dir="/opt/ml/checkpoints",
        log_fn=logger,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_len_multiple=cfg.preprocess.max_len_multiple,
    )
    with open(os.path.join(output_dir, "package_versions.json"), "w") as f:
        json.dump(versions, f, indent=2)

    # Model lineage: the launcher's record (commit, data, code, hyperparameters, image) + this machine's runtime
    # (GPU, CUDA, full pip freeze) + metrics, written into model.tar.gz and output.tar.gz.
    launch_path = os.path.join(os.environ["SM_CHANNEL_CONFIG"], "lineage.json")
    launch = json.load(open(launch_path, encoding="utf-8")) if os.path.exists(launch_path) else {}
    if not launch:
        print("WARNING: no lineage.json in the config channel; model lineage is runtime-only", flush=True)
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model") if cfg.train.save_model else None
    record = write_model_lineage(launch, summary, model_dir, output_dir)
    print("model_lineage:", json.dumps({"git_sha": record.get("code", {}).get("git_sha"),
                                        "processed_md5": record.get("data", {}).get("processed_md5"),
                                        "runtime": record["environment"]["runtime"]}), flush=True)
    logger.log_artifacts(output_dir, "outputs")
    print("summary:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
