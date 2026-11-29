"""Validate SageMaker request bodies against the AWS API schema offline (nothing is sent)."""
import io
import json
import tarfile

import botocore.session
import pytest
from botocore.validate import ParamValidator

from sentiment_extraction.config import Infra, load_config
from sentiment_extraction.pipelines import sagemaker as smu

INFRA = Infra(bucket="sentiment-extraction-dev-000000000000-use1",
              role_arn="arn:aws:iam::000000000000:role/sentiment-extraction-dev-sagemaker-execution",
              secret_arn="arn:aws:secretsmanager:us-east-1:000000000000:secret:sentiment-extraction/dev/dagshub-mlflow-abc")


@pytest.fixture(scope="module")
def sm_model():
    return botocore.session.get_session().get_service_model("sagemaker")


def _validate(sm_model, op, params):
    report = ParamValidator().validate(params, sm_model.operation_model(op).input_shape)
    assert not report.has_errors(), report.generate_report()


def test_training_spec_valid_and_spot(sm_model):
    cfg = load_config(overrides={"sagemaker.use_spot": True})
    spec = smu.training_job_spec(cfg, INFRA, "se-train-f0-abcdef12-20261129-120000", "s3://b/code/x/sourcedir.tar.gz",
                                 "s3://b/data/processed/md5/", "s3://b/runs/j/", "runid123", "abcdef12" * 5)
    _validate(sm_model, "CreateTrainingJob", spec)
    assert spec["EnableManagedSpotTraining"] is True
    assert spec["ResourceConfig"]["InstanceType"] == "ml.g6.xlarge"
    assert spec["StoppingCondition"]["MaxWaitTimeInSeconds"] >= spec["StoppingCondition"]["MaxRuntimeInSeconds"]
    assert json.loads(spec["HyperParameters"]["sagemaker_program"]) == "sm_train.py"
    assert "PASSWORD" not in json.dumps(spec["Environment"])  # credentials never go into the job definition


def test_training_spec_on_demand(sm_model):
    cfg = load_config(overrides={"sagemaker.use_spot": False})
    spec = smu.training_job_spec(cfg, INFRA, "se-train-f0-abcdef12-20261129-120000", "s3://b/code/x/sourcedir.tar.gz",
                                 "s3://b/data/processed/md5/", "s3://b/runs/j/", "runid123", "abcdef12" * 5)
    _validate(sm_model, "CreateTrainingJob", spec)
    assert spec["EnableManagedSpotTraining"] is False
    assert "MaxWaitTimeInSeconds" not in spec["StoppingCondition"]  # AWS rejects it without spot


def test_all_folds_scales_runtime(sm_model):
    cfg = load_config(overrides={"train.fold": -1})
    spec = smu.training_job_spec(cfg, INFRA, "n", "s3://b/c", "s3://b/d/", "s3://b/r/", "r", "s" * 40)
    assert spec["StoppingCondition"]["MaxRuntimeInSeconds"] == cfg.data.n_folds * cfg.sagemaker.max_runtime_s


def test_processing_spec_valid(sm_model):
    cfg = load_config()
    spec = smu.processing_job_spec(cfg, INFRA, "se-preprocess-abcdef12-20261129-120000",
                                   "s3://b/code/x/sourcedir.tar.gz", "s3://b/data/raw/md5/", "s3://b/runs/j/",
                                   {"git_sha": "abcdef12" * 5})
    _validate(sm_model, "CreateProcessingJob", spec)
    assert spec["ProcessingResources"]["ClusterConfig"]["InstanceType"] == "ml.t3.medium"


def test_source_package_layout():
    with tarfile.open(fileobj=io.BytesIO(smu.package_source()), mode="r:gz") as tar:
        names = set(tar.getnames())
    assert {"sm_train.py", "sm_preprocess.py", "sm_predict.py", "requirements.txt",
            "sentiment_extraction/inference/predict.py", "sentiment_extraction/pipelines/predict.py",
            "sentiment_extraction/__init__.py", "sentiment_extraction/training/trainer.py",
            "sentiment_extraction/data/span_codec.py"} <= names
    assert not any("__pycache__" in n for n in names)


def test_environment_values_within_sagemaker_limit():
    cfg = load_config()
    long_lineage = {"git_sha": "a" * 40, "raw_uri": "s3://" + "x" * 300}
    specs = [
        smu.processing_job_spec(cfg, INFRA, "n", "s3://b/c", "s3://b/r/", "s3://b/cfg/", long_lineage),
        smu.training_job_spec(cfg, INFRA, "n", "s3://b/c", "s3://b/d/", "s3://b/r/", "r" * 32, "s" * 40),
    ]
    for spec in specs:
        for k, v in spec.get("Environment", {}).items():
            assert len(v) <= 256, f"{k} is {len(v)} chars (SageMaker max 256)"
