import pytest

from sentiment_extraction.config import DEFAULT_CONFIG, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.model.name == "roberta-base"
    assert cfg.sagemaker.instance_type == "ml.g4dn.xlarge"
    assert cfg.sagemaker.use_spot is True
    assert (cfg.train.lr, cfg.train.batch_size, cfg.train.epochs, cfg.train.fold) == (3e-5, 32, 3, -1)
    assert "us-east-1" in cfg.image("gpu") and "-gpu-" in cfg.image("gpu")
    assert "-cpu-" in cfg.image("cpu")


def test_on_demand_rejected():
    with pytest.raises(ValueError, match="spot"):
        load_config(DEFAULT_CONFIG, {"sagemaker.use_spot": False})


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(DEFAULT_CONFIG, {"train.learning_rate": 1e-5})


def test_bad_fold_rejected():
    with pytest.raises(ValueError, match="fold"):
        load_config(DEFAULT_CONFIG, {"train.fold": 7})


def test_preprocess_runner_defaults_to_local():
    assert load_config().preprocess.runner == "local"


def test_bad_preprocess_runner_rejected():
    with pytest.raises(ValueError, match="runner"):
        load_config(DEFAULT_CONFIG, {"preprocess.runner": "emr"})
