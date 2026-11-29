"""SageMaker Processing entry point. Runs inside the PyTorch CPU DLC.

/opt/ml/processing/input/raw     <- data/raw (content-addressed S3 prefix)
/opt/ml/processing/input/config  <- config.resolved.yaml + lineage.json (git sha, raw md5, job name, image)
/opt/ml/processing/output        -> data/processed
"""
import importlib.metadata as md
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sentiment_extraction.config import load_config  # noqa: E402
from sentiment_extraction.data.preprocess import PreprocessSettings, run  # noqa: E402

BASE = "/opt/ml/processing"


def main():
    cfg = load_config(os.path.join(BASE, "input", "config", "config.resolved.yaml"))
    settings = PreprocessSettings(
        tokenizer_name=cfg.preprocess.tokenizer_name, n_folds=cfg.data.n_folds, seed=cfg.data.seed,
        split_punct=cfg.preprocess.split_punct, fix_mojibake=cfg.preprocess.fix_mojibake,
        max_len_multiple=cfg.preprocess.max_len_multiple,
    )
    lineage_path = os.path.join(BASE, "input", "config", "lineage.json")
    lineage = json.load(open(lineage_path)) if os.path.exists(lineage_path) else {}
    lineage["package_versions"] = {p: md.version(p) for p in ("transformers", "tokenizers", "pandas", "scikit-learn")}
    run(os.path.join(BASE, "input", "raw"), os.path.join(BASE, "output"),
        cfg.data.train_file, cfg.data.inference_file, settings, lineage)


if __name__ == "__main__":
    main()
