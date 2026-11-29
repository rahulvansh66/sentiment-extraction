"""Preprocessing regression tests (need the roberta-base tokenizer, so marked slow).

- Notebook parity: with test_size=0 the src/ pipeline must reproduce experiments/preprocessing.ipynb byte for byte.
  Pinned by md5, so this still holds after data/processed is regenerated with a holdout.
- Holdout: the configured split (data.test_size) is stratified, disjoint from the folds and loses no rows.
"""
import hashlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sentiment_extraction.config import REPO_ROOT, load_config
from sentiment_extraction.data.preprocess import PreprocessSettings, run
from sentiment_extraction.data.span_codec import SpanCodec, predict_span, span_from_tokens
from sentiment_extraction.evaluation.metrics import jaccard

pytestmark = pytest.mark.slow
RAW = REPO_ROOT / "data" / "raw"

# md5 (LF line endings) of the notebook's outputs: data/processed before the holdout existed (dvc md5 ffae61c0...)
NOTEBOOK_MD5 = {
    "train_folds.csv": "1500e3ee8acb060bd30f56f82c6c0181",
    "inference.csv": "fbf0a1f6ddd2a5e452bf63f08695f614",
}
META_KEYS = {"model_name", "n_folds", "seed", "test_size", "max_len", "split_punct", "fix_mojibake", "ctx_shift",
             "context_format", "question", "mojibake", "stats"}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _run(tmp_path_factory, name, **overrides):
    cfg = load_config()
    out = tmp_path_factory.mktemp(name)
    settings = replace(PreprocessSettings.from_config(cfg), **overrides)
    meta = run(str(RAW), str(out), cfg.data.train_file, cfg.data.inference_file, settings)
    return out, meta


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("roberta-base")


@pytest.fixture(scope="module")
def notebook_parity(tmp_path_factory):
    return _run(tmp_path_factory, "parity", test_size=0.0, n_folds=5)  # the notebook used 5 folds


@pytest.fixture(scope="module")
def with_holdout(tmp_path_factory):
    return _run(tmp_path_factory, "holdout")  # data.test_size from config/config.yaml


# ---------------------------------------------------------------- notebook parity (test_size = 0)
def test_notebook_outputs_reproduced_exactly(notebook_parity):
    out, meta = notebook_parity
    for name, expected in NOTEBOOK_MD5.items():
        assert md5(out / name) == expected, name
    assert not (out / "test.csv").exists()
    assert meta["max_len"] == 128
    assert meta["stats"]["train_rows"] == 27480 and meta["stats"]["dropped_train_rows"] == 1
    assert meta["stats"]["test_rows"] == 0


def test_oracle_ceiling_matches_notebook(notebook_parity, tokenizer):
    """Perfect start/end logits + neutral rule: notebook §8 reports 0.9663 overall, 94.99% exact recovery."""
    out, meta = notebook_parity
    df = pd.read_csv(out / "train_folds.csv", keep_default_na=False)
    L = meta["max_len"]
    codec = SpanCodec(tokenizer, L, meta["split_punct"], meta["fix_mojibake"])

    def one_hot(p):
        v = np.full(L, -10.0); v[p] = 10.0; return v

    enc = [codec.encode(s, t, a, b) for s, t, a, b in zip(df.sentiment, df.text, df.start_char, df.end_char)]
    rec = [span_from_tokens(t, e["offsets"], e["start_position"], e["end_position"]) for t, e in zip(df.text, enc)]
    exact = np.mean([r == g.strip() for r, g in zip(rec, df.selected_text)])
    pred = [predict_span(s, t, one_hot(e["start_position"]), one_hot(e["end_position"]), e["offsets"])
            for s, t, e in zip(df.sentiment, df.text, enc)]
    score = np.mean([jaccard(p, g) for p, g in zip(pred, df.selected_text)])
    assert round(exact, 4) == 0.9499
    assert round(score, 4) == 0.9663


# ---------------------------------------------------------------- holdout (configured test_size)
def test_holdout_size_and_no_lost_rows(with_holdout, notebook_parity):
    out, meta = with_holdout
    train = pd.read_csv(out / "train_folds.csv", keep_default_na=False)
    test = pd.read_csv(out / "test.csv", keep_default_na=False)
    everything = pd.read_csv(notebook_parity[0] / "train_folds.csv", keep_default_na=False)
    test_size = load_config().data.test_size

    assert len(test) == pytest.approx(test_size * len(everything), abs=3)
    assert not set(train.textID) & set(test.textID)                       # no leakage
    assert set(train.textID) | set(test.textID) == set(everything.textID)  # nothing lost
    assert meta["stats"]["test_rows"] == len(test) and meta["stats"]["train_rows"] == len(train)
    assert list(test.columns) == ["textID", "text", "sentiment", "selected_text", "start_char", "end_char"]


def test_holdout_and_folds_are_stratified(with_holdout, notebook_parity):
    out, _ = with_holdout
    train = pd.read_csv(out / "train_folds.csv", keep_default_na=False)
    test = pd.read_csv(out / "test.csv", keep_default_na=False)
    overall = pd.read_csv(notebook_parity[0] / "train_folds.csv").sentiment.value_counts(normalize=True)
    assert (test.sentiment.value_counts(normalize=True) - overall).abs().max() < 0.005
    mix = pd.crosstab(train["kfold"], train["sentiment"], normalize="index")
    assert (mix.max() - mix.min()).max() < 0.005
    assert sorted(train.kfold.unique()) == list(range(load_config().data.n_folds))


def test_holdout_spans_encode(with_holdout, tokenizer):
    """Every holdout row has a valid gold span inside max_len (the trainer scores test like val)."""
    out, meta = with_holdout
    test = pd.read_csv(out / "test.csv", keep_default_na=False)
    codec = SpanCodec(tokenizer, meta["max_len"], meta["split_punct"], meta["fix_mojibake"])
    for t, s, e, sel, sent in zip(test.text, test.start_char, test.end_char, test.selected_text, test.sentiment):
        assert t[s:e] == sel
        enc = codec.encode(sent, t, s, e)
        assert enc["end_position"] >= enc["start_position"]


def test_meta_is_deterministic(with_holdout):
    """No run-specific fields: identical data must keep an identical DVC hash (no needless retraining)."""
    _, meta = with_holdout
    assert set(meta) == META_KEYS
    assert "lineage" not in meta
    assert set(meta["stats"]["sentiment_mix"]) == {"train", "test"}
    json.dumps(meta)  # serialisable without numpy types


def test_stale_test_csv_removed_when_holdout_disabled(tmp_path):
    cfg = load_config()
    (tmp_path / "test.csv").write_text("stale\n")
    run(str(RAW), str(tmp_path), cfg.data.train_file, cfg.data.inference_file,
        replace(PreprocessSettings.from_config(cfg), test_size=0.0))
    assert not (tmp_path / "test.csv").exists()
