"""Regression tests: src/ must reproduce what experiments/preprocessing.ipynb produced."""
import numpy as np
import pandas as pd
import pytest

from sentiment_extraction.config import REPO_ROOT, load_config
from sentiment_extraction.data.preprocess import PreprocessSettings, run
from sentiment_extraction.data.span_codec import SpanCodec, predict_span, span_from_tokens
from sentiment_extraction.evaluation.metrics import jaccard

pytestmark = pytest.mark.slow
RAW = REPO_ROOT / "data" / "raw"
PROCESSED = REPO_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("roberta-base")


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    cfg = load_config()
    out = tmp_path_factory.mktemp("processed")
    settings = PreprocessSettings(tokenizer_name=cfg.preprocess.tokenizer_name, n_folds=cfg.data.n_folds,
                                  seed=cfg.data.seed, split_punct=cfg.preprocess.split_punct,
                                  fix_mojibake=cfg.preprocess.fix_mojibake,
                                  max_len_multiple=cfg.preprocess.max_len_multiple)
    meta = run(str(RAW), str(out), cfg.data.train_file, cfg.data.inference_file, settings)
    return out, meta


def test_train_folds_identical_to_notebook_output(generated):
    out, meta = generated
    assert (out / "train_folds.csv").read_bytes() == (PROCESSED / "train_folds.csv").read_bytes()
    assert meta["max_len"] == 128
    assert meta["stats"]["train_rows"] == 27480 and meta["stats"]["dropped_train_rows"] == 1


def test_inference_identical_to_notebook_output(generated):
    out, _ = generated
    assert (out / "inference.csv").read_bytes() == (PROCESSED / "inference.csv").read_bytes()


def test_folds_stratified(generated):
    out, _ = generated
    df = pd.read_csv(out / "train_folds.csv", keep_default_na=False)
    mix = pd.crosstab(df["kfold"], df["sentiment"], normalize="index")
    assert (mix.max() - mix.min()).max() < 0.005


def test_oracle_ceiling_matches_notebook(generated, tokenizer):
    """Perfect start/end logits + neutral rule: notebook §8 reports 0.9663 overall, 94.99% exact recovery."""
    out, meta = generated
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


def test_meta_is_deterministic(generated):
    """No run-specific fields: identical data must keep an identical DVC hash (no needless retraining)."""
    out, meta = generated
    assert "lineage" not in meta
    assert set(meta) == {"model_name", "n_folds", "seed", "max_len", "split_punct", "fix_mojibake", "ctx_shift",
                         "context_format", "question", "mojibake", "stats"}
