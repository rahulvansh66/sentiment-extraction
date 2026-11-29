"""`predict` stage launcher logic and job spec (offline; nothing is sent to AWS)."""
import botocore.session
import pytest
from botocore.validate import ParamValidator

from sentiment_extraction.config import Infra, load_config
from sentiment_extraction.pipelines import predict as pr
from sentiment_extraction.pipelines import sagemaker as smu

INFRA = Infra(bucket="b", role_arn="arn:aws:iam::000000000000:role/r",
              secret_arn="arn:aws:secretsmanager:us-east-1:000000000000:secret:s")
RUN = {"model_uri": "s3://b/output/se-train-fall-x/output/model.tar.gz", "model_etag": "e1",
       "model_s3_version_id": "v1", "mlflow_run_id": "r1", "sagemaker_job_name": "se-train-fall-x",
       "git_sha": "a" * 40, "data_md5": "d1"}


def test_model_from_report_uses_ensemble_score():
    m = pr.model_from_report(RUN, {"test_ensemble_jaccard": 0.71, "test_jaccard": 0.70, "folds": [{}, {}, {}]})
    assert m["model_uri"] == RUN["model_uri"] and m["expected_test_jaccard"] == 0.71


def test_single_fold_expected_score_is_its_test_jaccard():
    assert pr.expected_test_score({"test_jaccard": 0.7, "folds": [{"fold": 0}]}) == 0.7
    assert pr.expected_test_score({"test_jaccard": 0.7, "folds": [{}, {}]}) is None  # multi-fold needs the ensemble


def test_report_without_model_is_rejected():
    with pytest.raises(SystemExit):
        pr.model_from_report({**RUN, "model_uri": ""}, {})


def test_model_object_must_be_the_recorded_one():
    model = pr.model_from_report(RUN, {})
    pr.check_model_unchanged({"ETag": '"e1"', "VersionId": "v1"}, model)
    with pytest.raises(SystemExit):
        pr.check_model_unchanged({"ETag": '"e2"', "VersionId": "v1"}, model)
    with pytest.raises(SystemExit):
        pr.check_model_unchanged({"ETag": '"e1"', "VersionId": "v2"}, model)


def test_verify():
    ok = pr.verify({"metrics": {"verify_test_ensemble_jaccard": 0.7120}}, 0.7100, 0.005)
    assert ok["verified"] and ok["verify_abs_diff"] == pytest.approx(0.002)
    bad = pr.verify({"metrics": {"verify_test_ensemble_jaccard": 0.69}}, 0.71, 0.005)
    assert not bad["verified"] and "verify_abs_diff" in bad
    skipped = pr.verify({}, 0.71, 0.005)
    assert not skipped["verified"] and "reason" in skipped and "verify_abs_diff" not in skipped


def test_predict_spec_valid():
    cfg = load_config()
    spec = smu.predict_job_spec(cfg, INFRA, "se-predict-abcdef12-20261129-120000", "s3://b/code/x/sourcedir.tar.gz",
                                RUN["model_uri"], "s3://b/data/processed/md5/", "s3://b/runs/j/", "a" * 40, "r1")
    model = botocore.session.get_session().get_service_model("sagemaker")
    report = ParamValidator().validate(spec, model.operation_model("CreateProcessingJob").input_shape)
    assert not report.has_errors(), report.generate_report()
    assert spec["ProcessingResources"]["ClusterConfig"]["InstanceType"] == cfg.predict.instance_type
    assert "sm_predict.py" in spec["AppSpecification"]["ContainerEntrypoint"][-1]
    inputs = {i["InputName"]: i["S3Input"]["S3Uri"] for i in spec["ProcessingInputs"]}
    assert inputs["model"] == RUN["model_uri"]


def test_predict_spec_rejects_non_archive_model():
    with pytest.raises(ValueError):
        smu.predict_job_spec(load_config(), INFRA, "n", "s3://b/c", "s3://b/output/job/output/", "s3://b/d/",
                             "s3://b/r/", "a" * 40, "r1")
