"""Data / code / model lineage. All offline: S3 and MLflow are stubbed, no AWS job is started."""
import hashlib
import io
import json
import tarfile

import pytest
from dvc_data.hashfile.hash_info import HashInfo
from dvc_data.hashfile.meta import Meta
from dvc_data.hashfile.tree import Tree

from sentiment_extraction.config import REPO_ROOT, load_config
from sentiment_extraction.pipelines import sagemaker as smu
from sentiment_extraction.pipelines import train as train_pipeline
from sentiment_extraction.tracking import lineage as lin


# ---------------------------------------------------------------- data lineage
def _dvc_reference_md5(directory):
    """What DVC itself would write to dvc.lock for this directory."""
    tree = Tree()
    for f in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = tuple(f.relative_to(directory).parts)
        tree.add(rel, Meta(), HashInfo("md5", hashlib.md5(f.read_bytes()).hexdigest()))
    tree.digest()
    return tree.hash_info.value.removesuffix(".dir")


def test_dvc_dir_md5_matches_dvc(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.csv").write_bytes(b"x,y\n1,2\n")
    (tmp_path / "a.json").write_bytes(b'{"k": 1}\n')
    (tmp_path / "sub" / "c.txt").write_bytes(b"hello\r\n")
    assert lin.dvc_dir_md5(tmp_path) == _dvc_reference_md5(tmp_path)


def test_dvc_dir_md5_matches_locked_raw_data():
    if not (REPO_ROOT / "data" / "raw" / "train.csv").exists():
        pytest.skip("data/raw not pulled")
    assert lin.dvc_dir_md5(REPO_ROOT / "data" / "raw") == lin.dvc_out_md5("data/raw")


def test_verified_data_md5_rejects_modified_data(tmp_path, monkeypatch):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.csv").write_text("a\n")
    locked = lin.dvc_dir_md5(tmp_path / "d")              # what `dvc commit` recorded
    monkeypatch.setattr(lin, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(lin, "dvc_out_md5", lambda p: locked)
    assert lin.verified_data_md5("d") == locked

    (tmp_path / "d" / "f.csv").write_text("changed\n")  # local edit without `dvc commit`
    with pytest.raises(SystemExit, match="does not match the DVC lock"):
        lin.verified_data_md5("d")


def test_verified_data_md5_rejects_untracked(monkeypatch):
    monkeypatch.setattr(lin, "dvc_out_md5", lambda p: None)
    with pytest.raises(SystemExit, match="not DVC-tracked"):
        lin.verified_data_md5("data/whatever")


def test_raw_provenance_recorded():
    prov = lin.raw_provenance("data/raw")
    assert prov["source"].startswith("https://www.kaggle.com/competitions/tweet-sentiment-extraction")
    assert {"train.csv", "inference.csv"} <= set(prov["files"])
    assert prov["license"] and prov["retrieved"]


def test_upstream_preprocess_run_links_by_output_md5(tmp_path):
    report = tmp_path / "run.json"
    report.write_text(json.dumps({"output_md5": "abc", "mlflow_run_id": "r1", "job_name": "se-preprocess-x",
                                  "git_sha": "f" * 40, "raw_md5": "raw", "runner": "local"}))
    up = lin.upstream_preprocess_run("abc", report)
    assert up["mlflow_run_id"] == "r1" and up["job_name"] == "se-preprocess-x"
    assert lin.upstream_preprocess_run("other", report) == {}         # a different dataset version: no false link
    assert lin.upstream_preprocess_run("abc", tmp_path / "missing.json") == {}


# ---------------------------------------------------------------- code lineage
def test_uv_lock_is_part_of_clean_tree_check():
    assert "uv.lock" in lin.TRACKED_PATHS


def test_package_is_deterministic_and_line_ending_independent(tmp_path, monkeypatch):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    monkeypatch.setattr(smu, "_source_files", lambda: [(lf, "m.py")])
    first = smu.package_source()
    assert smu.package_source() == first                                 # same bytes every time
    monkeypatch.setattr(smu, "_source_files", lambda: [(crlf, "m.py")])
    assert smu.package_source() == first                                 # Windows CRLF checkout -> same package
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as tar:
        member = tar.getmember("m.py")
        assert member.mtime == 0 and member.uid == 0 and tar.extractfile(member).read() == b"a = 1\nb = 2\n"


class FakeS3:
    """Just enough of boto3's S3 client for the lineage helpers."""

    class exceptions:
        class ClientError(Exception):
            def __init__(self, code):
                self.response = {"Error": {"Code": code}}

    def __init__(self):
        self.objects, self.puts = {}, 0

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self.exceptions.ClientError("404")
        o = self.objects[Key]
        return {"Metadata": o["Metadata"], "ETag": '"etag123"', "ContentLength": len(o["Body"]),
                "VersionId": "v1"}

    def put_object(self, Bucket, Key, Body, Metadata=None):
        self.puts += 1
        self.objects[Key] = {"Body": Body, "Metadata": Metadata or {}}


def test_code_uploaded_once_and_never_overwritten():
    s3 = FakeS3()
    uri, digest = smu.upload_code_once(s3, "bkt", "a" * 40)
    assert uri == f"s3://bkt/code/{'a' * 40}/sourcedir.tar.gz"
    assert s3.objects[f"code/{'a' * 40}/sourcedir.tar.gz"]["Metadata"]["sha256"] == digest
    assert smu.upload_code_once(s3, "bkt", "a" * 40) == (uri, digest) and s3.puts == 1   # second launch: no rewrite


def test_code_upload_detects_same_commit_different_code():
    s3 = FakeS3()
    s3.objects[f"code/{'b' * 40}/sourcedir.tar.gz"] = {"Body": b"x", "Metadata": {"sha256": "0" * 64}}
    with pytest.raises(SystemExit, match="exists with sha256"):
        smu.upload_code_once(s3, "bkt", "b" * 40)


# ---------------------------------------------------------------- model lineage
def _tags():
    return {"stage": "train", "code_uri": "s3://b/code/x/sourcedir.tar.gz", "code_sha256": "c" * 64,
            "config_hash": "abc123", "data_md5": "d" * 32, "data_uri": "s3://b/data/processed/d/",
            "raw_md5": "r" * 32, "image": "img:tag", "image_digest": "sha256:" + "e" * 64,
            "instance_type": "ml.g4dn.xlarge", "spot": True}


def test_build_lineage_covers_data_code_params_env():
    cfg = load_config()
    info = {"git_sha": "f" * 40, "git_branch": "main", "git_remote": "https://github.com/x/y.git", "git_dirty": False}
    rec = train_pipeline.build_lineage(cfg, info, "se-train-f0-x", "run1", _tags(), {"mlflow_run_id": "pre1"}, None)
    assert rec["run"] == {"mlflow_run_id": "run1", "mlflow_experiment": cfg.tracking.mlflow_experiment,
                          "sagemaker_job_name": "se-train-f0-x", "stage": "train"}
    assert rec["code"]["git_sha"] == "f" * 40 and rec["code"]["code_sha256"] == "c" * 64
    assert rec["data"]["processed_md5"] == "d" * 32 and rec["data"]["raw_md5"] == "r" * 32
    assert rec["data"]["upstream_preprocess"]["mlflow_run_id"] == "pre1"
    assert rec["data"]["raw_provenance"]["source"].startswith("https://www.kaggle.com/")
    assert rec["hyperparameters"]["lr"] == cfg.train.lr and rec["hyperparameters"]["epochs"] == cfg.train.epochs
    assert rec["environment"]["image_digest"].startswith("sha256:")
    assert "transformers==" in rec["environment"]["requirements"]
    # never ships credentials: no credential variable names, and none of the real values from .env
    text = json.dumps(rec)
    assert not any(k in text for k in ("MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_USERNAME", "DAGSHUB_TOKEN"))
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        secrets = [line.split("=", 1)[1].strip().strip("'\"") for line in env_file.read_text().splitlines()
                   if "=" in line and any(s in line.split("=", 1)[0] for s in ("PASSWORD", "TOKEN"))]
        assert not any(v and v in text for v in secrets)


def test_smoke_overrides_recorded_in_lineage():
    cfg = load_config()
    info = {"git_sha": "f" * 40, "git_branch": "b", "git_remote": "r", "git_dirty": False}
    rec = train_pipeline.build_lineage(cfg, info, "n", "r", {**_tags(), "stage": "smoke"}, {}, train_pipeline.SMOKE)
    assert rec["hyperparameters"]["smoke"] == train_pipeline.SMOKE


def test_write_model_lineage_ships_inside_model_dir(tmp_path):
    model_dir, out_dir = tmp_path / "model", tmp_path / "out"
    rec = lin.write_model_lineage({"code": {"git_sha": "f" * 40}, "environment": {"image": "img"}},
                                  {"best_val_jaccard": 0.71, "folds": [{"fold": 0}], "flag": True},
                                  model_dir, out_dir)
    for d in (model_dir, out_dir):
        written = json.loads((d / "lineage.json").read_text())
        assert written["code"]["git_sha"] == "f" * 40
        assert written["metrics"] == {"best_val_jaccard": 0.71}                 # numbers only
        assert written["environment"]["image"] == "img"                         # launcher fields kept
        assert written["environment"]["runtime"]["python"]
        freeze = (d / "requirements.lock.txt").read_text().splitlines()
        assert any(line.lower().startswith("pyyaml==") for line in freeze)     # transitive deps included
        assert written["environment"]["pip_freeze_sha256"] == hashlib.sha256("\n".join(freeze).encode()).hexdigest()
    assert rec["metrics"]["best_val_jaccard"] == 0.71


def test_write_model_lineage_without_saved_model(tmp_path):
    lin.write_model_lineage({}, {"best_val_jaccard": 0.5}, None, tmp_path / "out")
    assert (tmp_path / "out" / "lineage.json").exists()


def test_model_identity_pins_s3_version():
    s3 = FakeS3()
    s3.objects["output/job/output/model.tar.gz"] = {"Body": b"weights", "Metadata": {}}
    ident = train_pipeline.model_identity(s3, "bkt", "s3://bkt/output/job/output/model.tar.gz")
    assert ident == {"model_s3_version_id": "v1", "model_etag": "etag123", "model_bytes": 7}


def test_model_identity_empty_when_no_model_saved():
    # save_model: false -> SageMaker still reports a model URI but uploads nothing
    assert train_pipeline.model_identity(FakeS3(), "bkt", "s3://bkt/output/job/output/model.tar.gz") == {}


def test_registration_failure_is_not_fatal(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(train_pipeline.mu, "register_model_version", boom)
    assert train_pipeline.register_model("run", "s3://b/m.tar.gz", {"best_val_jaccard": 0.7}, {}) == ""


def test_lineage_and_config_share_the_job_config_channel():
    """sm_train.py reads lineage.json from the same channel as config.resolved.yaml (runs/<job>/)."""
    src = (REPO_ROOT / "entrypoints" / "sm_train.py").read_text(encoding="utf-8")
    assert 'os.path.join(os.environ["SM_CHANNEL_CONFIG"], "lineage.json")' in src
    launcher = (REPO_ROOT / "src" / "sentiment_extraction" / "pipelines" / "train.py").read_text(encoding="utf-8")
    assert 'f"runs/{name}/lineage.json"' in launcher and 'config_uri = f"s3://{infra.bucket}/runs/{name}/"' in launcher
