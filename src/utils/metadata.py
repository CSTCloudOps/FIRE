"""Run metadata helpers."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_git_commit_hash(cwd: str | Path = ".") -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "nogit"


def build_run_metadata(config: dict[str, Any], cwd: str | Path = ".") -> dict[str, Any]:
    proj = config.get("project", {})
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_version": proj.get("data_version", "unknown"),
        "config_version": proj.get("config_version", "unknown"),
        "git_commit_hash": get_git_commit_hash(cwd=cwd),
    }
