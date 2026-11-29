"""SageMaker Processing entry point for the `predict` stage. Runs inside the PyTorch CPU DLC.

/opt/ml/processing/input/model   <- model.tar.gz of the chosen training run (fold<k>/, data_meta.json, lineage.json)
/opt/ml/processing/input/data    <- data/processed (inference.csv; test.csv for the verification pass)
/opt/ml/processing/input/config  <- config.resolved.yaml
/opt/ml/processing/output        -> submission.csv (id,selected_text), summary.json, inference_logits.npz
"""
import importlib.metadata as md
import json
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentiment_extraction.config import load_config  # noqa: E402
from sentiment_extraction.evaluation.metrics import span_metrics  # noqa: E402
from sentiment_extraction.evaluation.submission import OUTPUT_ID, SOURCE_ID, SUBMISSION_FILE, write_submission  # noqa: E402
from sentiment_extraction.inference.predict import predict_ensemble  # noqa: E402

BASE = "/opt/ml/processing"
MODEL_DIR = "/tmp/model"


def main():
    cfg = load_config(os.path.join(BASE, "input", "config", "config.resolved.yaml"))
    p = cfg.predict
    versions = {k: md.version(k) for k in ("torch", "transformers", "tokenizers", "pandas")}
    print("package_versions:", json.dumps(versions), flush=True)

    archive = os.path.join(BASE, "input", "model", "model.tar.gz")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(MODEL_DIR, filter="data")

    data_dir = os.path.join(BASE, "input", "data")
    splits = {"inference": pd.read_csv(os.path.join(data_dir, "inference.csv"), keep_default_na=False)}
    test_path = os.path.join(data_dir, "test.csv")
    if p.verify_on_test and os.path.exists(test_path):
        splits["test"] = pd.read_csv(test_path, keep_default_na=False)

    t0 = time.time()
    results, info = predict_ensemble(MODEL_DIR, splits, batch_size=p.batch_size)
    info["predict_seconds"] = round(time.time() - t0, 1)

    out_dir = os.path.join(BASE, "output")
    os.makedirs(out_dir, exist_ok=True)
    inf = splits["inference"]
    n = write_submission(inf[SOURCE_ID], results["inference"]["preds"], os.path.join(out_dir, SUBMISSION_FILE))
    np.savez_compressed(os.path.join(out_dir, "inference_logits.npz"), start=results["inference"]["start"],
                        end=results["inference"]["end"], **{OUTPUT_ID: inf[SOURCE_ID].values})
    summary = {**info, "submission_rows": n, "package_versions": versions}
    if "test" in splits:  # same model + decoding on the labelled holdout: must reproduce training's ensemble score
        test = splits["test"]
        metrics, _ = span_metrics(results["test"]["preds"], test["selected_text"], test["sentiment"],
                                  "verify_test_ensemble")
        summary["metrics"] = metrics
        print(" ".join(f"{k}={v:.5f}" for k, v in metrics.items()), flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"submission: {n} rows from {len(info['folds'])} fold(s) in {info['predict_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
