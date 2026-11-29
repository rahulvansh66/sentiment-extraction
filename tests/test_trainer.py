"""End-to-end trainer test on CPU with a tiny randomly initialised RoBERTa-QA (real tokenizer, ~1M params).

Checks the metric contract (val_/train_/test_ + run-level summary), output files, the 2-fold test ensemble and
the spot-restart path. Needs torch (not a project dependency; SageMaker jobs use the DLC's):
    uv run --with torch pytest tests/test_trainer.py
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sentiment_extraction.config import REPO_ROOT, TrainConfig  # noqa: E402
from sentiment_extraction.training.trainer import run_training, summarize  # noqa: E402

pytestmark = pytest.mark.slow
SPLIT = ["jaccard", "exact", "jaccard_posneg"]


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    from transformers import AutoTokenizer, RobertaConfig, RobertaForQuestionAnswering

    d = tmp_path_factory.mktemp("tiny-roberta")
    tok = AutoTokenizer.from_pretrained("roberta-base")
    cfg = RobertaConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=136, type_vocab_size=1, pad_token_id=1)
    torch.manual_seed(0)
    RobertaForQuestionAnswering(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """60 train rows in 2 folds + 24 holdout rows, taken from the real processed data."""
    src = REPO_ROOT / "data" / "processed"
    d = tmp_path_factory.mktemp("data")
    df = pd.read_csv(src / "train_folds.csv", keep_default_na=False)
    df = df.groupby("sentiment").head(28).sample(frac=1, random_state=0).reset_index(drop=True)  # 84 rows, mixed
    train, test = df.iloc[:60].copy(), df.iloc[60:].drop(columns="kfold")
    train["kfold"] = [i % 2 for i in range(len(train))]
    train.to_csv(d / "train_folds.csv", index=False)
    test.to_csv(d / "test.csv", index=False)
    infer = pd.read_csv(src / "inference.csv", keep_default_na=False)
    infer.groupby("sentiment").head(6).to_csv(d / "inference.csv", index=False)  # 18 rows, every sentiment
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def cfg():
    return TrainConfig(fold=-1, epochs=1, batch_size=8, evals_per_epoch=1, top_k=5, save_model=False,
                       train_eval_samples=16)


@pytest.fixture(scope="module")
def trained(tiny_model_dir, data_dir, cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    ckpt = tmp_path_factory.mktemp("ckpt")
    logged = []
    summary = run_training(cfg, tiny_model_dir, str(data_dir), str(out / "model"), str(out / "data"),
                           checkpoint_dir=str(ckpt), log_fn=lambda m, step=None: logged.append(dict(m)))
    return summary, logged, out / "data", ckpt


def test_per_fold_results_have_val_train_and_test(trained):
    summary, _, _, _ = trained
    assert [r["fold"] for r in summary["folds"]] == [0, 1]
    for r in summary["folds"]:
        for split in ("val", "train", "test"):
            for m in SPLIT:
                assert f"{split}_{m}" in r, f"{split}_{m}"
        assert {"val_loss", "train_eval_loss", "test_loss", "best_epoch"} <= set(r)
        assert "epoch" not in r


def test_run_level_summary(trained):
    summary, _, _, _ = trained
    folds = summary["folds"]
    assert summary["best_val_jaccard"] == pytest.approx(sum(r["val_jaccard"] for r in folds) / 2)
    assert summary["test_jaccard"] == pytest.approx(sum(r["test_jaccard"] for r in folds) / 2)
    assert summary["overfit_gap_jaccard"] == pytest.approx(summary["best_train_jaccard"] - summary["best_val_jaccard"])
    assert "test_ensemble_jaccard" in summary and 0 <= summary["test_ensemble_jaccard"] <= 1
    for k in ("test_loss", "test_exact", "test_jaccard_pos", "test_jaccard_neg", "test_jaccard_neu",
              "best_val_jaccard_posneg", "best_val_exact", "best_epoch"):
        assert k in summary, k


def test_logged_metrics(trained):
    _, logged, _, _ = trained
    evals = [m for m in logged if "val_jaccard" in m]
    assert len(evals) == 2  # one eval per fold (1 epoch, evals_per_epoch=1)
    for m in evals:
        assert {"fold", "epoch", "train_loss", "lr", "grad_norm", "samples_per_s", "train_jaccard"} <= set(m)
        assert not any(k.startswith("test_") for k in m)  # test is never scored during training
    tests = [m for m in logged if "test_jaccard" in m and "fold" in m]
    assert [m["fold"] for m in tests] == [0, 1]
    assert any("epoch_time_s" in m for m in logged)
    assert "best_val_jaccard" in logged[-1]  # AMT reads the last printed value


def test_output_files(trained):
    summary, _, data_out, ckpt = trained
    for k in (0, 1):
        preds = pd.read_csv(data_out / f"test_preds_fold{k}.csv", keep_default_na=False)
        assert len(preds) == 24 and {"pred", "jaccard"} <= set(preds.columns)
        assert (data_out / f"test_logits_fold{k}.npz").exists()
        assert (ckpt / f"fold{k}" / f"test_logits_fold{k}.npz").exists()  # survives a spot restart
        assert (data_out / f"oof_fold{k}.csv").exists()
    on_disk = json.loads((data_out / "metrics.json").read_text())
    assert on_disk["test_jaccard"] == pytest.approx(summary["test_jaccard"])
    # every per-tweet output uses `id`, never the data's `textID`
    for name in ("test_preds_fold0.csv", "oof_fold0.csv"):
        cols = pd.read_csv(data_out / name, nrows=0).columns
        assert "id" in cols and "textID" not in cols, name
    for name in ("test_logits_fold0.npz", "oof_logits_fold0.npz", "inference_logits_fold0.npz"):
        assert "id" in np.load(data_out / name, allow_pickle=True).files, name


def test_submission(trained, data_dir):
    _, _, data_out, ckpt = trained
    infer = pd.read_csv(data_dir / "inference.csv", keep_default_na=False)
    sub = pd.read_csv(data_out / "submission.csv", keep_default_na=False)
    assert list(sub.columns) == ["id", "selected_text"]
    assert sub["id"].tolist() == infer["textID"].tolist()               # every inference row, in order
    assert all(p in t for p, t in zip(sub["selected_text"], infer["text"]))  # spans are substrings of the tweet
    neutral = infer["sentiment"] == "neutral"
    assert (sub.loc[neutral, "selected_text"] == infer.loc[neutral, "text"]).all()  # neutral rule
    for k in (0, 1):
        assert (ckpt / f"fold{k}" / f"inference_logits_fold{k}.npz").exists()  # survives a spot restart


def test_spot_restart_reuses_finished_folds(trained, tiny_model_dir, data_dir, cfg, tmp_path):
    """Second run on the same checkpoint dir: folds are skipped, test metrics come from done.json and the ensemble
    is rebuilt from the checkpointed logits (the output dir of a restarted spot instance starts empty)."""
    summary, _, _, ckpt = trained
    again = run_training(cfg, tiny_model_dir, str(data_dir), str(tmp_path / "model"), str(tmp_path / "data"),
                         checkpoint_dir=str(ckpt), log_fn=lambda m, step=None: None)
    assert again["test_jaccard"] == pytest.approx(summary["test_jaccard"])
    assert again["test_ensemble_jaccard"] == pytest.approx(summary["test_ensemble_jaccard"])


def test_no_test_csv_skips_test_metrics(tiny_model_dir, data_dir, cfg, tmp_path):
    no_test = tmp_path / "data_in"
    no_test.mkdir()
    for name in ("train_folds.csv", "meta.json"):
        (no_test / name).write_bytes((data_dir / name).read_bytes())
    s = run_training(replace(cfg, fold=0, train_eval_samples=0), tiny_model_dir, str(no_test), str(tmp_path / "m"),
                     str(tmp_path / "d"), log_fn=lambda m, step=None: None)
    assert "best_val_jaccard" in s
    assert not any(k.startswith(("test_", "best_train_")) for k in s)  # train_eval_samples=0 -> no train_*


def test_summarize_handles_legacy_done_json():
    """done.json files written before this change have only val_* keys and an `epoch`-less shape."""
    s = summarize([{"fold": 0, "val_jaccard": 0.7, "val_loss": 0.8}])
    assert s == {"best_val_jaccard": 0.7, "best_val_loss": 0.8}
