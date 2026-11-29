"""Raw Kaggle CSVs -> training-ready data (port of experiments/preprocessing.ipynb §2-§9).

Outputs in `out_dir`:
    train_folds.csv  textID, text, sentiment, selected_text, start_char, end_char, kfold   (train + validation)
    test.csv         textID, text, sentiment, selected_text, start_char, end_char   (labelled holdout,
                     stratified by sentiment, split off BEFORE the folds; scored once per run, never for selection)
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
from sklearn.model_selection import StratifiedKFold, train_test_split

from sentiment_extraction.data.span_codec import MOJIBAKE, CTX_SHIFT, SpanCodec, span_from_tokens

SENTIMENTS = {"positive", "neutral", "negative"}
TRAIN_COLS = ["textID", "text", "sentiment", "selected_text", "start_char", "end_char", "kfold"]
TEST_COLS = ["textID", "text", "sentiment", "selected_text", "start_char", "end_char"]
INFER_COLS = ["textID", "text", "sentiment"]


@dataclass(frozen=True)
class PreprocessSettings:
    tokenizer_name: str = "roberta-base"
    n_folds: int = 5
    seed: int = 42
    split_punct: bool = True
    fix_mojibake: bool = True
    max_len_multiple: int = 32
    test_size: float = 0.1   # 0 = no holdout (reproduces the notebook's outputs exactly)

    @classmethod
    def from_config(cls, cfg) -> "PreprocessSettings":
        """The one place config/config.yaml is mapped to preprocessing settings (local, SageMaker, tests)."""
        return cls(tokenizer_name=cfg.preprocess.tokenizer_name, n_folds=cfg.data.n_folds, seed=cfg.data.seed,
                   split_punct=cfg.preprocess.split_punct, fix_mojibake=cfg.preprocess.fix_mojibake,
                   max_len_multiple=cfg.preprocess.max_len_multiple, test_size=cfg.data.test_size)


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


def split_holdout(train: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified (by sentiment) labelled holdout, split off before the CV folds so it never influences
    training, model selection or tuning. Deterministic for a given seed. Row order is preserved in both parts."""
    if test_size == 0:
        return train.reset_index(drop=True), train.iloc[0:0].copy()
    if not 0 < test_size < 0.5:
        raise ValueError(f"test_size must be in [0, 0.5), got {test_size}")
    rest, test = train_test_split(train, test_size=test_size, stratify=train["sentiment"], random_state=seed,
                                  shuffle=True)
    return rest.sort_index().reset_index(drop=True), test.sort_index().reset_index(drop=True)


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
    """§6-§7: every row encodes within max_len and every gold span maps to real context tokens.
    `train` is every labelled row (folds + holdout)."""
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


def codec_for_tokenizer(tokenizer, tokenizer_name: str, meta: dict, labelled: pd.DataFrame, infer: pd.DataFrame,
                        max_len_multiple: int, min_token_recovery: float) -> tuple[SpanCodec, dict]:
    """Codec + effective meta for training/inference with `tokenizer` on data preprocessed for meta["model_name"].

    Same tokenizer as preprocessing: meta is used unchanged (the RoBERTa path). Otherwise max_len and span recovery
    depend on the tokenizer, so they are re-measured on every split exactly like `preprocess` does (deterministic),
    every gold span must map to tokens, and exact recovery must reach `min_token_recovery`. Folds and holdout are
    tokenizer-independent and are reused as-is."""
    flags = (meta["split_punct"], meta["fix_mojibake"])
    if tokenizer_name == meta["model_name"]:
        return SpanCodec(tokenizer, meta["max_len"], *flags), meta
    probe = SpanCodec(tokenizer, 10**6, *flags)
    max_len = choose_max_len(probe, labelled, infer, multiple=max_len_multiple)
    codec = SpanCodec(tokenizer, max_len, *flags)
    recovery = check_encodings(codec, labelled, infer)["exact_token_recovery"]
    if recovery < min_token_recovery:
        raise ValueError(f"{tokenizer_name}: exact span recovery {recovery:.4f} < train.min_token_recovery "
                         f"{min_token_recovery} (preprocessed with {meta['model_name']}: "
                         f"{meta['stats'].get('exact_token_recovery')})")
    effective = {**meta, "model_name": tokenizer_name, "max_len": max_len, "preprocessed_with": meta["model_name"],
                 "stats": {**meta["stats"], "exact_token_recovery": recovery}}
    return codec, effective


def preprocess(train_raw: pd.DataFrame, infer_raw: pd.DataFrame, settings: PreprocessSettings, tokenizer=None):
    """Pure transform. Returns (train_folds, test, inference, meta)."""
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(settings.tokenizer_name)

    labelled, infer = clean(train_raw, infer_raw)
    n_dropped = len(train_raw) - len(labelled)
    labelled = add_char_spans(labelled)
    train, test = split_holdout(labelled, settings.test_size, settings.seed)
    train = add_folds(train, settings.n_folds, settings.seed)

    # max_len covers every split, so no row anywhere is truncated
    probe = SpanCodec(tokenizer, max_len=10**6, split_punct=settings.split_punct, fix_moji=settings.fix_mojibake)
    max_len = choose_max_len(probe, labelled, infer, multiple=settings.max_len_multiple)
    codec = SpanCodec(tokenizer, max_len, settings.split_punct, settings.fix_mojibake)
    checks = check_encodings(codec, labelled, infer)

    meta = {
        "model_name": settings.tokenizer_name,
        "n_folds": settings.n_folds,
        "seed": settings.seed,
        "test_size": settings.test_size,
        "max_len": max_len,
        "split_punct": settings.split_punct,
        "fix_mojibake": settings.fix_mojibake,
        "ctx_shift": CTX_SHIFT,
        "context_format": "' ' + text",
        "question": "sentiment",
        "mojibake": MOJIBAKE,
        "stats": {
            "train_rows": len(train), "test_rows": len(test), "inference_rows": len(infer),
            "dropped_train_rows": n_dropped,
            "fold_sizes": train["kfold"].value_counts().sort_index().tolist(),
            "sentiment_mix": {
                split: {k: round(float(v), 4) for k, v in df["sentiment"].value_counts(normalize=True).sort_index().items()}
                for split, df in (("train", train), ("test", test)) if len(df)
            },
            **checks,
        },
    }
    return train[TRAIN_COLS], test[TEST_COLS], infer[INFER_COLS], meta


def run(raw_dir: str, out_dir: str, train_file: str, inference_file: str, settings: PreprocessSettings) -> dict:
    """IO wrapper: read raw CSVs, transform, write outputs, verify the written files round-trip."""
    train_raw = pd.read_csv(os.path.join(raw_dir, train_file))      # same parsing as the notebook (§1)
    infer_raw = pd.read_csv(os.path.join(raw_dir, inference_file))
    train, test, infer, meta = preprocess(train_raw, infer_raw, settings)

    os.makedirs(out_dir, exist_ok=True)
    # explicit "\n" so the files are byte-identical whether written on Windows or in the Linux container
    train.to_csv(os.path.join(out_dir, "train_folds.csv"), index=False, lineterminator="\n")
    test_path = os.path.join(out_dir, "test.csv")
    if len(test):
        test.to_csv(test_path, index=False, lineterminator="\n")
    elif os.path.exists(test_path):  # a stale holdout from an earlier run must not survive test_size=0
        os.remove(test_path)
    infer.to_csv(os.path.join(out_dir, "inference.csv"), index=False, lineterminator="\n")
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    for name, df in (("train_folds.csv", train), ("test.csv", test)):
        if not len(df):
            continue
        chk = pd.read_csv(os.path.join(out_dir, name), keep_default_na=False)
        assert len(chk) == len(df)
        assert all(t[s:e] == sel for t, s, e, sel in zip(chk["text"], chk["start_char"], chk["end_char"],
                                                           chk["selected_text"]))
    assert not set(train["textID"]) & set(test["textID"]), "holdout leaks into train_folds"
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
