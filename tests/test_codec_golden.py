"""Golden regression test: the RoBERTa encoding must never change.

Pins a hash of every SpanCodec output (ids, attention/context masks, offsets, gold positions) for every row of
data/processed (train_folds + test holdout + inference) with roberta-base. The hash was recorded with the
original RoBERTa-only codec (commit 985b89c) before the codec was made tokenizer-agnostic, so any refactor that
alters a single RoBERTa token, offset or label fails here. roberta-large shares the tokenizer, so it is covered.
"""
import hashlib
import json

import pandas as pd
import pytest

from sentiment_extraction.config import REPO_ROOT
from sentiment_extraction.data.span_codec import SpanCodec

pytestmark = pytest.mark.slow
PROCESSED = REPO_ROOT / "data" / "processed"

# sha256 of the encodings of data/processed md5 682f061a058d463e3054b68439c1e61e (dvc.lock), roberta-base
GOLDEN = {
    "train_folds.csv": "497715e4d16b967513b2fd67d4ca423b9e3cec47dad3f0377160349d3084853c",
    "test.csv": "410f8db86f24ef9008ac08ac0d524c6e2ae41327e40e017539373d7cd82afb32",
    "inference.csv": "37ddcdf16925ec3a89233e9943f703102730e0acb4d49cc6e2b1dad802b0d26c",
}


def encodings_sha256(codec: SpanCodec, df: pd.DataFrame, labelled: bool) -> str:
    h = hashlib.sha256()
    for row in df.itertuples(index=False):
        e = (codec.encode(row.sentiment, row.text, row.start_char, row.end_char) if labelled
             else codec.encode(row.sentiment, row.text))
        h.update(json.dumps(e, sort_keys=True).encode())
    return h.hexdigest()


@pytest.fixture(scope="module")
def codec():
    from transformers import AutoTokenizer

    meta = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    assert meta["model_name"] == "roberta-base"
    return SpanCodec(AutoTokenizer.from_pretrained("roberta-base"), meta["max_len"], meta["split_punct"],
                     meta["fix_mojibake"])


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_roberta_encodings_unchanged(codec, name):
    path = PROCESSED / name
    if not path.exists():
        pytest.skip(f"{path} missing: run `dvc pull data/processed`")
    df = pd.read_csv(path, keep_default_na=False)
    assert encodings_sha256(codec, df, labelled="selected_text" in df.columns) == GOLDEN[name]
