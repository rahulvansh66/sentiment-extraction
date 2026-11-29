"""Raw Kaggle CSVs -> training-ready data (port of experiments/preprocessing.ipynb §2-§9).

Outputs in `out_dir`:
    train_folds.csv  textID, text, sentiment, selected_text, start_char, end_char, kfold
    inference.csv    textID, text, sentiment   (unlabelled set; predictions only)
    meta.json        settings training must reuse (max_len, tokenizer flags) + data stats. Deterministic: run
                     lineage lives in reports/preprocess/run.json, MLflow and CloudWatch, so identical data keeps
                     an identical DVC hash and does not trigger downstream retraining.

Run locally:  python -m sentiment_extraction.data.preprocess --raw-dir data/raw --out-dir data/processed
On SageMaker: entrypoints/sm_preprocess.py calls `run` with container paths.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from sentiment_extraction.data.span_codec import MOJIBAKE, CTX_SHIFT, SpanCodec, span_from_tokens

SENTIMENTS = {"positive", "neutral", "negative"}
TRAIN_COLS = ["textID", "text", "sentiment", "selected_text", "start_char", "end_char", "kfold"]
INFER_COLS = ["textID", "text", "sentiment"]


@dataclass(frozen=True)
class PreprocessSettings:
    tokenizer_name: str = "roberta-base"
    n_folds: int = 5
    seed: int = 42
    split_punct: bool = True
    fix_mojibake: bool = True
    max_len_multiple: int = 32


def clean(train_raw: pd.DataFrame, infer_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """§2: drop only unusable rows; never modify text (predictions must be exact substrings)."""
    train = train_raw.dropna(subset=["text", "selected_text"]).reset_index(drop=True)
    infer = infer_raw.copy()
    if not infer["text"].notna().all():
        raise ValueError("inference set has null text")
    if not (set(train["sentiment"]) == set(infer["sentiment"]) == SENTIMENTS):
        raise ValueError("unexpected sentiment labels")
    return train, infer


def add_char_spans(train: pd.DataFrame) -> pd.DataFrame:
    """§3: [start_char, end_char) into the original text; first occurrence if ambiguous."""
    starts = [t.find(s) for t, s in zip(train["text"], train["selected_text"])]
    bad = [i for i, s in enumerate(starts) if s < 0]
    if bad:
        raise ValueError(f"{len(bad)} rows where selected_text is not a substring, e.g. row {bad[0]}")
    train = train.assign(start_char=starts, end_char=[s + len(sel) for s, sel in zip(starts, train["selected_text"])])
    assert all(t[s:e] == sel for t, s, e, sel in
               zip(train["text"], train["start_char"], train["end_char"], train["selected_text"]))
    return train


def add_folds(train: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """§4: stratified by sentiment."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train = train.copy()
    train["kfold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train, train["sentiment"])):
        train.loc[val_idx, "kfold"] = fold
    assert (train["kfold"] >= 0).all()
    return train


def choose_max_len(codec: SpanCodec, *dfs: pd.DataFrame, multiple: int) -> int:
    """§6: longest tokenized example (after the §5b fixes) rounded up, so nothing is truncated."""
    longest = max(len(codec.tokenize(s, t)[0]) for df in dfs for s, t in zip(df["sentiment"], df["text"]))
    return int(math.ceil(longest / multiple) * multiple)


def check_encodings(codec: SpanCodec, train: pd.DataFrame, infer: pd.DataFrame) -> dict:
    """§6-§7: every row encodes within max_len and every gold span maps to real context tokens."""
    exact = 0
    for s, t, a, b, sel in zip(train["sentiment"], train["text"], train["start_char"], train["end_char"],
                               train["selected_text"]):
        e = codec.encode(s, t, a, b)
        for k in ("start_position", "end_position"):
            lo, hi = e["offsets"][e[k]]
            assert hi > lo and e["context_mask"][e[k]] == 1
        assert e["end_position"] >= e["start_position"]
        rec = span_from_tokens(t, e["offsets"], e["start_position"], e["end_position"])
        assert sel.strip() in rec or not sel.strip()
        exact += rec == sel.strip()
    for s, t in zip(infer["sentiment"], infer["text"]):
        codec.encode(s, t)
    return {"exact_token_recovery": exact / len(train)}


def preprocess(train_raw: pd.DataFrame, infer_raw: pd.DataFrame, settings: PreprocessSettings, tokenizer=None):
    """Pure transform. Returns (train_folds, inference, meta)."""
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(settings.tokenizer_name)

    train, infer = clean(train_raw, infer_raw)
    n_dropped = len(train_raw) - len(train)
    train = add_folds(add_char_spans(train), settings.n_folds, settings.seed)

    probe = SpanCodec(tokenizer, max_len=10**6, split_punct=settings.split_punct, fix_moji=settings.fix_mojibake)
    max_len = choose_max_len(probe, train, infer, multiple=settings.max_len_multiple)
    codec = SpanCodec(tokenizer, max_len, settings.split_punct, settings.fix_mojibake)
    checks = check_encodings(codec, train, infer)

    meta = {
        "model_name": settings.tokenizer_name,
        "n_folds": settings.n_folds,
        "seed": settings.seed,
        "max_len": max_len,
        "split_punct": settings.split_punct,
        "fix_mojibake": settings.fix_mojibake,
        "ctx_shift": CTX_SHIFT,
        "context_format": "' ' + text",
        "question": "sentiment",
        "mojibake": MOJIBAKE,
        "stats": {
            "train_rows": len(train), "inference_rows": len(infer), "dropped_train_rows": n_dropped,
            "fold_sizes": train["kfold"].value_counts().sort_index().tolist(),
            **checks,
        },
    }
    return train[TRAIN_COLS], infer[INFER_COLS], meta


def run(raw_dir: str, out_dir: str, train_file: str, inference_file: str, settings: PreprocessSettings) -> dict:
    """IO wrapper: read raw CSVs, transform, write outputs, verify the written files round-trip."""
    train_raw = pd.read_csv(os.path.join(raw_dir, train_file))      # same parsing as the notebook (§1)
    infer_raw = pd.read_csv(os.path.join(raw_dir, inference_file))
    train, infer, meta = preprocess(train_raw, infer_raw, settings)

    os.makedirs(out_dir, exist_ok=True)
    # explicit "\n" so the files are byte-identical whether written on Windows or in the Linux container
    train.to_csv(os.path.join(out_dir, "train_folds.csv"), index=False, lineterminator="\n")
    infer.to_csv(os.path.join(out_dir, "inference.csv"), index=False, lineterminator="\n")
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    chk = pd.read_csv(os.path.join(out_dir, "train_folds.csv"), keep_default_na=False)
    assert len(chk) == len(train)
    assert all(t[s:e] == sel for t, s, e, sel in zip(chk["text"], chk["start_char"], chk["end_char"],
                                                       chk["selected_text"]))
    print(json.dumps({k: v for k, v in meta.items() if k != "mojibake"}, indent=2), flush=True)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-file", default="train.csv")
    p.add_argument("--inference-file", default="inference.csv")
    p.add_argument("--settings-json", default="", help="PreprocessSettings as JSON (default values otherwise)")
    a = p.parse_args(argv)
    settings = PreprocessSettings(**json.loads(a.settings_json)) if a.settings_json else PreprocessSettings()
    run(a.raw_dir, a.out_dir, a.train_file, a.inference_file, settings)


if __name__ == "__main__":
    main()
