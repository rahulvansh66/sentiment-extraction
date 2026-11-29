"""Submission file for the unlabelled inference set (data/processed/inference.csv).

Format (one row per inference tweet, in input order):

    id,selected_text
    f87dea47db,"Last session of the day  http://twitpic.com/67ezh"

`id` is the tweet's textID (see OUTPUT_ID). `selected_text` is always double-quoted (embedded quotes doubled,
RFC 4180), so spans with commas, quotes or leading/trailing spaces survive any CSV reader. LF line endings on every OS.
"""
from __future__ import annotations

from typing import Iterable

SUBMISSION_FILE = "submission.csv"
SOURCE_ID = "textID"   # tweet id column in data/processed/*.csv (Kaggle's name; kept so the data version is stable)
OUTPUT_ID = "id"       # tweet id column in every file training writes: submission, oof/test preds, logits .npz
COLUMNS = (OUTPUT_ID, "selected_text")


def with_output_id(df):
    """Rename the data id column to the output convention, for any per-tweet file written by training."""
    return df.rename(columns={SOURCE_ID: OUTPUT_ID})


def format_submission(ids: Iterable, spans: Iterable[str]) -> str:
    ids, spans = list(ids), list(spans)
    if len(ids) != len(spans):
        raise ValueError(f"{len(ids)} ids but {len(spans)} predictions")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in the inference set")
    rows = [",".join(COLUMNS)]
    for i, span in zip(ids, spans):
        i = str(i)
        if any(c in i for c in ',"\r\n'):
            raise ValueError(f"id needs quoting: {i!r}")
        rows.append(f'{i},"{str(span).replace(chr(34), chr(34) * 2)}"')
    return "\n".join(rows) + "\n"


def write_submission(ids: Iterable, spans: Iterable[str], path: str) -> int:
    """Write the submission CSV; returns the number of rows."""
    text = format_submission(ids, spans)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return text.count("\n") - 1
