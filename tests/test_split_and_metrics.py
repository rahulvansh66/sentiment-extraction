"""Fast unit tests (no tokenizer, no torch): holdout split, span metrics, run-level metric definitions."""
import re

import numpy as np
import pandas as pd
import pytest

from sentiment_extraction.data.preprocess import PreprocessSettings, add_folds, split_holdout
from sentiment_extraction.evaluation.metrics import jaccard, span_metrics
from sentiment_extraction.config import load_config


@pytest.fixture
def labelled():
    rng = np.random.default_rng(0)
    n = 1000
    sent = rng.choice(["neutral", "positive", "negative"], size=n, p=[0.4, 0.31, 0.29])
    return pd.DataFrame({"textID": [f"id{i}" for i in range(n)], "sentiment": sent, "text": "x", "selected_text": "x"})


# ---------------------------------------------------------------- split_holdout
def test_split_sizes_disjoint_and_complete(labelled):
    rest, test = split_holdout(labelled, 0.1, seed=42)
    assert len(test) == 100 and len(rest) == 900
    assert not set(rest.textID) & set(test.textID)
    assert set(rest.textID) | set(test.textID) == set(labelled.textID)


def test_split_is_stratified(labelled):
    _, test = split_holdout(labelled, 0.1, seed=42)
    diff = test.sentiment.value_counts(normalize=True) - labelled.sentiment.value_counts(normalize=True)
    assert diff.abs().max() < 0.01


def test_split_is_deterministic_and_seed_dependent(labelled):
    a = split_holdout(labelled, 0.1, seed=42)[1].textID.tolist()
    b = split_holdout(labelled, 0.1, seed=42)[1].textID.tolist()
    c = split_holdout(labelled, 0.1, seed=7)[1].textID.tolist()
    assert a == b and a != c


def test_split_keeps_original_row_order(labelled):
    rest, test = split_holdout(labelled, 0.1, seed=42)
    for part in (rest, test):
        ids = [int(t[2:]) for t in part.textID]
        assert ids == sorted(ids)


def test_zero_test_size_is_identity(labelled):
    rest, test = split_holdout(labelled, 0.0, seed=42)
    assert rest.equals(labelled) and len(test) == 0


@pytest.mark.parametrize("bad", [-0.1, 0.5, 0.9])
def test_invalid_test_size_rejected(labelled, bad):
    with pytest.raises(ValueError):
        split_holdout(labelled, bad, seed=42)


def test_folds_built_only_from_non_holdout_rows(labelled):
    rest, test = split_holdout(labelled, 0.1, seed=42)
    folds = add_folds(rest, 5, 42)
    assert len(folds) == 900 and set(folds.kfold) == set(range(5))


def test_settings_from_config_carries_test_size():
    cfg = load_config()
    s = PreprocessSettings.from_config(cfg)
    assert s.test_size == cfg.data.test_size == 0.1
    assert (s.n_folds, s.seed, s.tokenizer_name) == (cfg.data.n_folds, cfg.data.seed, cfg.preprocess.tokenizer_name)


def test_config_rejects_bad_test_size_and_train_eval_samples():
    with pytest.raises(ValueError, match="test_size"):
        load_config(overrides={"data.test_size": 0.6})
    with pytest.raises(ValueError, match="train_eval_samples"):
        load_config(overrides={"train.train_eval_samples": -1})


# ---------------------------------------------------------------- span_metrics
def test_span_metrics_values():
    preds = ["love it", "so bad", "the whole tweet here", "happy"]
    golds = ["love it", "bad", "the whole tweet here", "very happy day"]
    sents = ["positive", "negative", "neutral", "positive"]
    m, scores = span_metrics(preds, golds, sents, "val")

    expected = [1.0, 0.5, 1.0, 1 / 3]
    assert scores == pytest.approx(expected)
    assert m["val_jaccard"] == pytest.approx(np.mean(expected))
    assert m["val_jaccard_pos"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert m["val_jaccard_neg"] == pytest.approx(0.5)
    assert m["val_jaccard_neu"] == pytest.approx(1.0)
    assert m["val_jaccard_posneg"] == pytest.approx((1.0 + 0.5 + 1 / 3) / 3)
    assert m["val_exact"] == pytest.approx(0.5)


def test_span_metrics_exact_ignores_surrounding_whitespace():
    m, _ = span_metrics([" hi there"], ["hi there "], ["positive"], "test")
    assert m["test_exact"] == 1.0


def test_span_metrics_prefix_and_missing_sentiments():
    m, _ = span_metrics(["a"], ["a"], ["neutral"], "train")
    assert set(m) == {"train_jaccard", "train_exact", "train_jaccard_neu"}  # no posneg without pos/neg rows


def test_jaccard_matches_competition_definition():
    assert jaccard("Hello World", "hello world") == 1.0
    assert jaccard("", "") == 1.0
    assert jaccard("a b", "b c") == pytest.approx(1 / 3)


# ---------------------------------------------------------------- SageMaker metric regexes
def test_metric_regexes_match_only_their_own_name():
    from sentiment_extraction.pipelines.sagemaker import TRAIN_METRICS

    eval_line = ("fold=0 epoch=1.00000 train_loss=1.10000 lr=0.00002 grad_norm=3.20000 samples_per_s=110.00000 "
                 "val_loss=0.90000 val_jaccard=0.70000 val_exact=0.41000 val_jaccard_neg=0.52000 "
                 "val_jaccard_neu=0.97000 val_jaccard_pos=0.51000 val_jaccard_posneg=0.51500 "
                 "train_eval_loss=0.70000 train_jaccard=0.74000 train_jaccard_pos=0.58000")
    summary_line = ("best_val_jaccard=0.71000 best_val_jaccard_pos=0.52000 best_train_jaccard=0.76000 "
                    "overfit_gap_jaccard=-0.05000 test_loss=0.85000 test_jaccard=0.70500")
    found = {m["Name"]: [float(x) for x in re.findall(m["Regex"], eval_line + "\n" + summary_line)]
             for m in TRAIN_METRICS}
    assert found["val_jaccard"] == [0.7]                # not best_val_jaccard
    assert found["val_jaccard_pos"] == [0.51]           # not best_val_jaccard_pos
    assert found["train_loss"] == [1.1]                # not train_eval_loss
    assert found["train_jaccard"] == [0.74]             # not best_train_jaccard
    assert found["best_val_jaccard"] == [0.71]          # AMT objective
    assert found["overfit_gap_jaccard"] == [-0.05]      # negative values parse
    assert found["test_jaccard"] == [0.705]
    assert len(TRAIN_METRICS) <= 40                     # SageMaker limit
    assert len({m["Name"] for m in TRAIN_METRICS}) == len(TRAIN_METRICS)


def test_mlflow_dataset_input_entities():
    from sentiment_extraction.tracking.mlflow_utils import dataset_inputs

    (di,) = dataset_inputs({"processed": ("ffae61c0c701ddefc8e5ad6e54f98369", "s3://b/data/processed/ffae/")})
    assert di.dataset.name == "processed" and di.dataset.digest.startswith("ffae61c0")
    assert "s3://b/data/processed/ffae/" in di.dataset.source
    assert any(t.key == "mlflow.data.context" and t.value == "training" for t in di.tags)
