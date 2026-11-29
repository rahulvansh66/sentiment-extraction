"""Fold-ensemble inference from a model archive, on CPU with tiny randomly initialised RoBERTa-QA folds.

Needs torch (not a project dependency; SageMaker jobs use the DLC's):
    uv run --with torch pytest tests/test_inference.py
"""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from sentiment_extraction.config import REPO_ROOT  # noqa: E402
from sentiment_extraction.data.span_codec import SpanCodec  # noqa: E402
from sentiment_extraction.inference.predict import (archive_settings, fold_dirs, predict_ensemble,  # noqa: E402
                                                    predict_logits_trimmed)
from sentiment_extraction.training.trainer import encode_unlabelled, predict_logits  # noqa: E402

pytestmark = pytest.mark.slow
PROCESSED = REPO_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    """What training writes into model.tar.gz: fold<k>/ + data_meta.json + lineage.json."""
    from transformers import AutoTokenizer, RobertaConfig, RobertaForQuestionAnswering

    d = tmp_path_factory.mktemp("model")
    tok = AutoTokenizer.from_pretrained("roberta-base")
    cfg = RobertaConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=136, type_vocab_size=1, pad_token_id=1)
    for k in (0, 1, 10):  # 10 sorts after 1 numerically, not lexically
        torch.manual_seed(k)
        RobertaForQuestionAnswering(cfg).save_pretrained(d / f"fold{k}")
        tok.save_pretrained(d / f"fold{k}")
    meta = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    (d / "data_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "lineage.json").write_text(json.dumps({"hyperparameters": {"top_k": 5}}), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def inference_df():
    df = pd.read_csv(PROCESSED / "inference.csv", keep_default_na=False)
    return df.groupby("sentiment").head(8).reset_index(drop=True)  # 24 rows, every sentiment


def test_fold_dirs_numeric_order(archive):
    assert [p.rsplit("fold", 1)[1] for p in fold_dirs(str(archive))] == ["0", "1", "10"]


def test_archive_settings_require_top_k(archive, tmp_path):
    assert archive_settings(str(archive))["top_k"] == 5
    (tmp_path / "data_meta.json").write_text((archive / "data_meta.json").read_text(), encoding="utf-8")
    with pytest.raises(ValueError):
        archive_settings(str(tmp_path))  # no lineage.json -> decoding can't be reproduced


def test_trimmed_logits_match_full_padding(archive, inference_df):
    """Cutting each batch to its longest row must not change the logits at real positions."""
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    st = archive_settings(str(archive))
    codec = SpanCodec(AutoTokenizer.from_pretrained(archive / "fold0"), st["max_len"], st["split_punct"],
                      st["fix_mojibake"])
    ds, _ = encode_unlabelled(inference_df, codec)
    loader = DataLoader(ds, batch_size=8)
    model = AutoModelForQuestionAnswering.from_pretrained(archive / "fold0")
    full = predict_logits(model, loader, torch.device("cpu"), {"device_type": "cpu", "enabled": False})
    trimmed = predict_logits_trimmed(model, loader, torch.device("cpu"), st["max_len"])
    for f, t in zip(full, trimmed):
        assert f.shape == t.shape
        np.testing.assert_allclose(f, t, atol=1e-4)


def test_predict_ensemble(archive, inference_df):
    test = pd.read_csv(PROCESSED / "test.csv", keep_default_na=False).head(10)
    out, info = predict_ensemble(str(archive), {"inference": inference_df, "test": test}, batch_size=8,
                                 device=torch.device("cpu"))
    assert info["folds"] == ["fold0", "fold1", "fold10"] and info["top_k"] == 5
    assert info["rows"] == {"inference": 24, "test": 10}
    preds = out["inference"]["preds"]
    assert len(preds) == 24 and all(p in t for p, t in zip(preds, inference_df["text"]))
    neutral = inference_df["sentiment"] == "neutral"
    assert all(p == t for p, t, n in zip(preds, inference_df["text"], neutral) if n)  # neutral rule
    assert out["inference"]["start"].shape == (24, archive_settings(str(archive))["max_len"])
