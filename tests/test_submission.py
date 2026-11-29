"""submission.csv format: `id,selected_text`, spans always quoted, ids from the data's textID column."""
import csv
import io

import pandas as pd
import pytest

from sentiment_extraction.evaluation.submission import (COLUMNS, OUTPUT_ID, SOURCE_ID, format_submission,
                                                        with_output_id, write_submission)


def test_format_matches_expected_layout():
    text = format_submission(["1", "2", "3"], ["hate waiting", "absolutely love", "not good"])
    assert text == 'id,selected_text\n1,"hate waiting"\n2,"absolutely love"\n3,"not good"\n'


def test_awkward_spans_round_trip():
    spans = ['say "hi", ok', " leading and trailing ", "", "a,b", "it's"]
    ids = [f"t{i}" for i in range(len(spans))]
    rows = list(csv.reader(io.StringIO(format_submission(ids, spans))))
    assert tuple(rows[0]) == COLUMNS
    assert [r[0] for r in rows[1:]] == ids
    assert [r[1] for r in rows[1:]] == spans


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        format_submission(["a"], ["x", "y"])           # length mismatch
    with pytest.raises(ValueError):
        format_submission(["a", "a"], ["x", "y"])      # duplicate id
    with pytest.raises(ValueError):
        format_submission(["a,b"], ["x"])              # id would need quoting


def test_write_submission_uses_lf(tmp_path):
    path = tmp_path / "submission.csv"
    assert write_submission(["f87dea47db"], ["Last session"], str(path)) == 1
    assert path.read_bytes() == b'id,selected_text\nf87dea47db,"Last session"\n'


def test_with_output_id_renames_only_the_id_column():
    df = pd.DataFrame({SOURCE_ID: ["a"], "text": ["t"], "pred": ["p"]})
    assert list(with_output_id(df).columns) == [OUTPUT_ID, "text", "pred"]
    assert SOURCE_ID in df.columns  # input untouched
