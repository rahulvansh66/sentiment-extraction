"""Lineage facts recorded on every job: git commit, DVC data hashes, config hash."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import yaml

from sentiment_extraction.config import REPO_ROOT

# Paths whose uncommitted changes would make a job irreproducible
TRACKED_PATHS = ["src", "config", "entrypoints", "requirements", "dvc.yaml", "pyproject.toml"]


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


def dir_md5(path: Path) -> str:
    """Content hash of a local directory (used when DVC has not recorded it yet)."""
    h = hashlib.md5()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def config_hash(cfg_dict: dict) -> str:
    return hashlib.sha256(json.dumps(cfg_dict, sort_keys=True).encode()).hexdigest()[:12]
