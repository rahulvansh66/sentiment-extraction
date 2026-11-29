"""Experiment overlays (config/experiments/<name>.yaml) and tokenizer-agnostic encoding.

The baseline config, its DVC-tracked reports and the RoBERTa encodings (tests/test_codec_golden.py) must be
untouched by an experiment; an experiment may only change model/train/sagemaker.
"""
import json

import pandas as pd
import pytest

from sentiment_extraction.config import DEFAULT_CONFIG, REPO_ROOT, EXPERIMENTS_DIR, apply_overlay, load_config
from sentiment_extraction.pipelines import sagemaker as smu
from sentiment_extraction.pipelines import train as train_pipeline

from test_job_specs import INFRA

PROCESSED = REPO_ROOT / "data" / "processed"


# ---------------------------------------------------------------- overlay loading
def test_deberta_overlay_changes_only_backbone_and_compute():
    base, exp = load_config(), load_config(experiment="deberta-v3-base")
    assert exp.experiment == "deberta-v3-base" and base.experiment == ""
    assert exp.model.name == "microsoft/deberta-v3-base"
    assert (exp.sagemaker.instance_type, exp.sagemaker.use_spot) == ("ml.g6.xlarge", False)
    # one change at a time: data (folds), preprocessing and hyperparameters are inherited unchanged
    assert (exp.data, exp.preprocess, exp.train) == (base.data, base.preprocess, base.train)
    assert exp.sagemaker.gpu_image == base.sagemaker.gpu_image


def test_overlay_does_not_touch_base_file():
    before = DEFAULT_CONFIG.read_bytes()
    load_config(experiment="deberta-v3-base")
    assert DEFAULT_CONFIG.read_bytes() == before
    assert "experiment" not in load_config(experiment="deberta-v3-base").to_dict()


def test_every_committed_overlay_loads():
    names = [p.stem for p in EXPERIMENTS_DIR.glob("*.yaml")]
    assert "deberta-v3-base" in names
    for name in names:
        load_config(experiment=name)


@pytest.mark.parametrize("section", ["data", "preprocess", "project", "tracking"])
def test_overlay_cannot_change_dataset_or_tracking(section):
    with pytest.raises(ValueError, match="may only override"):
        apply_overlay({}, {section: {"seed": 1}}, "bad")


def test_overlay_unknown_key_rejected():
    raw = {"train": {"lr": 3e-5}}
    apply_overlay(raw, {"train": {"learning_rate": 1e-5}}, "typo")
    assert raw["train"] == {"lr": 3e-5, "learning_rate": 1e-5}  # merged, then rejected by load_config's schema


@pytest.mark.parametrize("name", ["", "Deberta", "a_b", "a.b", "-x", "x-", "../config", "x" * 25])
def test_invalid_experiment_names_rejected(name):
    with pytest.raises(ValueError, match="invalid experiment name"):
        load_config(experiment=name or "-")


def test_missing_experiment_lists_known():
    with pytest.raises(FileNotFoundError, match="deberta-v3-base"):
        load_config(experiment="does-not-exist")


# ---------------------------------------------------------------- launcher wiring
def test_experiment_reports_never_overwrite_baseline():
    assert train_pipeline.report_dir_for("", False) == REPO_ROOT / "reports" / "train"
    assert train_pipeline.report_dir_for("", True) == REPO_ROOT / "reports" / "smoke"
    assert train_pipeline.report_dir_for("deberta-v3-base", False) == \
        REPO_ROOT / "reports" / "experiments" / "deberta-v3-base" / "train"


def test_experiment_tag_on_training_job():
    spec = smu.training_job_spec(load_config(experiment="deberta-v3-base"), INFRA, "n", "s3://b/c", "s3://b/d/",
                                 "s3://b/r/", "r", "s" * 40)
    assert {"Key": "Experiment", "Value": "deberta-v3-base"} in spec["Tags"]
    base = smu.training_job_spec(load_config(), INFRA, "n", "s3://b/c", "s3://b/d/", "s3://b/r/", "r", "s" * 40)
    assert not any(t["Key"] == "Experiment" for t in base["Tags"])


def test_experiment_job_name_is_valid():
    name = smu.job_name("deberta-v3-base-smoke-fall", "a" * 40)
    assert len(name) <= 63
    assert all(c.isalnum() or c == "-" for c in name)


# ---------------------------------------------------------------- tokenizer-agnostic codec (needs HF downloads)
@pytest.fixture(scope="module")
def tokenizers():
    from transformers import AutoTokenizer
    return {n: AutoTokenizer.from_pretrained(n) for n in ("roberta-base", "microsoft/deberta-v3-base")}


@pytest.mark.slow
def test_tokenizer_profiles(tokenizers):
    from sentiment_extraction.data.span_codec import TokenizerProfile
    assert TokenizerProfile.detect(tokenizers["roberta-base"]) == TokenizerProfile("Ġ", False)
    assert TokenizerProfile.detect(tokenizers["microsoft/deberta-v3-base"]) == TokenizerProfile("▁", True)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["roberta-base", "microsoft/deberta-v3-base"])
def test_offsets_never_start_on_whitespace_and_spans_roundtrip(tokenizers, name):
    from sentiment_extraction.data.span_codec import SpanCodec, make_context, span_from_tokens
    codec = SpanCodec(tokenizers[name], 128)
    cases = [("positive", "so  happy today!!! yay", "happy today!!!"),
             ("negative", "worst day... ever ?", "worst day..."),
             ("negative", "I`m sad ï¿½ really", "sad")]
    for sentiment, text, sel in cases:
        a = text.index(sel)
        e = codec.encode(sentiment, text, a, a + len(sel))
        ctx = make_context(text)
        for lo, hi in e["offsets"]:
            assert hi == lo or not ctx[lo].isspace()
        assert span_from_tokens(text, e["offsets"], e["start_position"], e["end_position"]) == sel


@pytest.mark.slow
def test_same_tokenizer_uses_preprocessed_meta_unchanged(tokenizers):
    from sentiment_extraction.data.preprocess import codec_for_tokenizer
    meta = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    codec, eff = codec_for_tokenizer(tokenizers["roberta-base"], "roberta-base", meta, pd.DataFrame(),
                                     pd.DataFrame(), 32, 0.9)
    assert eff is meta and codec.max_len == meta["max_len"]


@pytest.mark.slow
def test_other_tokenizer_is_measured_and_gated(tokenizers):
    from sentiment_extraction.data.preprocess import codec_for_tokenizer
    if not (PROCESSED / "train_folds.csv").exists():
        pytest.skip("run `dvc pull data/processed`")
    meta = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    read = lambda n: pd.read_csv(PROCESSED / n, keep_default_na=False)  # noqa: E731
    labelled = pd.concat([read("train_folds.csv"), read("test.csv")])
    infer = read("inference.csv")
    tok = tokenizers["microsoft/deberta-v3-base"]
    codec, eff = codec_for_tokenizer(tok, "microsoft/deberta-v3-base", meta, labelled, infer, 32, 0.9)
    assert codec.max_len == 128 and eff["max_len"] == 128
    assert eff["preprocessed_with"] == "roberta-base" and eff["model_name"] == "microsoft/deberta-v3-base"
    assert round(eff["stats"]["exact_token_recovery"], 4) == 0.9506
    assert meta["max_len"] == 128 and meta["model_name"] == "roberta-base"  # input meta not mutated
    with pytest.raises(ValueError, match="min_token_recovery"):
        codec_for_tokenizer(tok, "microsoft/deberta-v3-base", meta, labelled.head(200), infer.head(0), 32, 0.999)


# ---------------------------------------------------------------- job environment parity
def test_job_requirements_pinned_to_uv_lock():
    """Every package pinned for SageMaker jobs must match uv.lock, so jobs load tokenizers exactly like local runs.
    (The DLC's protobuf 6.x broke sentencepiece 0.2.3, built against protobuf 7.36.)"""
    import re
    import tomllib
    locked = {p["name"]: p["version"] for p in tomllib.loads((REPO_ROOT / "uv.lock").read_text("utf-8"))["package"]}
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s#]+)", (REPO_ROOT / "requirements" / "sagemaker.txt")
                           .read_text("utf-8"), re.M))
    assert {"transformers", "sentencepiece", "protobuf"} <= set(pins)
    for name, version in pins.items():
        assert locked.get(name) == version, f"{name}=={version} in requirements/sagemaker.txt, uv.lock has {locked.get(name)}"


# ---------------------------------------------------------------- one-off compute overrides
def test_compute_overrides_parsed_and_typed():
    got = train_pipeline.parse_compute_overrides(["sagemaker.instance_type=ml.g5.xlarge", "sagemaker.use_spot=false",
                                                  "sagemaker.max_runtime_s=7200"])
    assert got == {"sagemaker.instance_type": "ml.g5.xlarge", "sagemaker.use_spot": False,
                   "sagemaker.max_runtime_s": 7200}
    cfg = load_config(overrides=got, experiment="deberta-v3-base")
    assert cfg.sagemaker.instance_type == "ml.g5.xlarge" and cfg.model.name == "microsoft/deberta-v3-base"


@pytest.mark.parametrize("item", ["train.lr=1e-5", "model.name=roberta-large", "data.seed=1", "sagemaker",
                                  "sagemaker.a.b=1"])
def test_compute_overrides_reject_non_compute_keys(item):
    with pytest.raises(SystemExit, match="sagemaker.<key>=<value>"):
        train_pipeline.parse_compute_overrides([item])
