"""Lineage facts recorded on every run.

Data:  DVC-compatible content hashes of inputs and outputs (verified against what is on disk), raw-data provenance.
Code:  git commit / branch / remote, clean-tree + pushed checks, config hash.
Model: `model_lineage` assembles the record shipped inside model.tar.gz and logged to MLflow.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import yaml

from sentiment_extraction.config import REPO_ROOT

# Paths whose uncommitted changes would make a run irreproducible. uv.lock pins the local environment that the
# local preprocess runner (and launchers) execute in.
TRACKED_PATHS = ["src", "config", "entrypoints", "requirements", "dvc.yaml", "pyproject.toml", "uv.lock"]
PREPROCESS_REPORT = REPO_ROOT / "reports" / "preprocess" / "run.json"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()


def git_info() -> dict:
    sha = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--", *TRACKED_PATHS))
    pushed = bool(_git("branch", "-r", "--contains", sha))
    remote = _git("remote", "get-url", "origin")
    return {"git_sha": sha, "git_branch": branch, "git_dirty": dirty, "git_pushed": pushed, "git_remote": remote}


def assert_reproducible(info: dict) -> None:
    if info["git_dirty"]:
        raise SystemExit(f"Uncommitted changes under {TRACKED_PATHS}. Commit first (or set "
                         "tracking.require_clean_git: false for throwaway runs).")
    if not info["git_pushed"]:
        raise SystemExit(f"HEAD {info['git_sha'][:8]} is not on any remote branch. `git push` first so the run's "
                         "commit can be fetched later.")


def dvc_out_md5(path: str, lock_file: Path = REPO_ROOT / "dvc.lock") -> str | None:
    """md5 of a DVC-tracked directory, from dvc.lock (pipeline outs) or a <path>.dvc file."""
    path = path.rstrip("/")
    if lock_file.exists():
        lock = yaml.safe_load(lock_file.read_text(encoding="utf-8")) or {}
        for stage in lock.get("stages", {}).values():
            for item in stage.get("outs", []) + stage.get("deps", []):
                if item.get("path", "").rstrip("/") == path:
                    return item["md5"].removesuffix(".dir")
    dvc_file = REPO_ROOT / f"{path}.dvc"
    if dvc_file.exists():
        out = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))["outs"][0]
        return out["md5"].removesuffix(".dir")
    return None


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dvc_dir_entries(path: Path) -> list[dict]:
    """[{"md5", "relpath"}] sorted by relpath: the exact listing DVC 3 hashes for a directory output."""
    path = Path(path)
    return sorted(({"md5": file_md5(f), "relpath": f.relative_to(path).as_posix()}
                   for f in path.rglob("*") if f.is_file()), key=lambda e: e["relpath"])


def dvc_dir_md5(path: Path) -> str:
    """DVC-compatible directory hash (same value DVC writes to dvc.lock, without the `.dir` suffix), so a run can
    record the hash of data it just produced, before `dvc commit`. Verified against dvc_data in tests."""
    return hashlib.md5(json.dumps(dvc_dir_entries(path), sort_keys=True).encode("utf-8")).hexdigest()


def verified_data_md5(path: str) -> str:
    """md5 of a DVC-tracked directory, refusing to continue if the files on disk differ from dvc.lock / .dvc.

    Without this check a launcher would upload modified local data under the locked hash, and every downstream
    record (S3 prefix, MLflow tags, model lineage) would point at the wrong dataset version.
    """
    locked = dvc_out_md5(path)
    if not locked:
        raise SystemExit(f"{path} is not DVC-tracked (no entry in dvc.lock or {path}.dvc)")
    actual = dvc_dir_md5(REPO_ROOT / path)
    if actual != locked:
        raise SystemExit(f"{path} on disk (md5 {actual}) does not match the DVC lock ({locked}). Run `dvc checkout "
                         f"{path}` to restore the locked version, or `dvc repro` + commit dvc.lock for the new one.")
    return locked


def raw_provenance(path: str) -> dict:
    """Source of the raw data, from the `desc`/`meta` fields of <path>.dvc (where it came from, licence, files)."""
    dvc_file = REPO_ROOT / f"{path}.dvc"
    if not dvc_file.exists():
        return {}
    doc = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
    out = doc.get("outs", [{}])[0]
    return {k: v for k, v in {"desc": out.get("desc"), **(out.get("meta") or {})}.items() if v is not None}


def upstream_preprocess_run(data_md5: str, report: Path = PREPROCESS_REPORT) -> dict:
    """The preprocess run that produced `data_md5` (from reports/preprocess/run.json), or {} if it is not the
    latest one. Links a training run back to the exact preprocessing run, its commit and its logs."""
    if not report.exists():
        return {}
    run = json.loads(report.read_text(encoding="utf-8"))
    if run.get("output_md5") != data_md5:
        return {}
    return {k: run[k] for k in ("job_name", "mlflow_run_id", "git_sha", "raw_md5", "runner", "cloudwatch_url")
            if run.get(k)}


def config_hash(cfg_dict: dict) -> str:
    return hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- model lineage (written inside the training job)
def pip_freeze() -> list[str]:
    """Every installed distribution, `name==version`, sorted. Captures transitive dependencies (e.g.
    huggingface-hub, safetensors) that requirements/sagemaker.txt does not pin."""
    import importlib.metadata as md

    pkgs = {}
    for dist in md.distributions():
        name = dist.metadata["Name"]
        if name:
            pkgs[name.lower()] = f"{name}=={dist.version}"
    return [pkgs[k] for k in sorted(pkgs)]


def runtime_environment() -> dict:
    """Python, platform, torch/CUDA/cuDNN and GPU of the machine that actually trained the model."""
    import platform
    import sys

    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        env.update({"torch": torch.__version__, "cuda": torch.version.cuda or "",
                    "cudnn": str(torch.backends.cudnn.version() or "")})
        if torch.cuda.is_available():
            env.update({"gpu": torch.cuda.get_device_name(0),
                        "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))})
    except ImportError:
        pass
    return env


def write_model_lineage(launch: dict, metrics: dict, model_dir: str | Path | None, output_dir: str | Path) -> dict:
    """Complete the launcher's lineage record with the runtime environment and evaluation metrics, and write it
    next to the weights (model.tar.gz/lineage.json) so the artifact describes itself even outside MLflow/S3.
    The full pip freeze is written alongside as requirements.lock.txt."""
    freeze = pip_freeze()
    record = {**launch,
              "environment": {**launch.get("environment", {}), "runtime": runtime_environment(),
                              "pip_freeze_sha256": hashlib.sha256("\n".join(freeze).encode()).hexdigest()},
              "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}
    for d in [output_dir] + ([model_dir] if model_dir else []):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / "lineage.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        (d / "requirements.lock.txt").write_text("\n".join(freeze) + "\n", encoding="utf-8")
    return record
