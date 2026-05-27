#!/usr/bin/env python3
"""Export paper-ready tables (booktabs LaTeX) and summary report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.utils.config import load_config
from src.utils.io import ensure_dir
from src.utils.metadata import build_run_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def _to_latex_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    return df.to_latex(index=False, escape=False, caption=caption, label=label, float_format="%.4f")


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    metadata = build_run_metadata(cfg, cwd=".")

    tdir = Path(cfg["paths"]["results_root"]) / "tables"
    rdir = Path(cfg["paths"]["results_root"]) / "reports"
    ensure_dir(tdir)
    ensure_dir(rdir)

    mapping = {
        "rq1_main.csv": ("RQ1 Lifetime Prediction", "tab:rq1"),
        "rq2_main.csv": ("RQ2 Anomaly Detection", "tab:rq2"),
        "rq3_main.csv": ("RQ3 Root Cause Localization", "tab:rq3"),
        "rq4_main.csv": ("RQ4 Recovery", "tab:rq4"),
    }

    generated = []
    for csv_name, (caption, label) in mapping.items():
        csv_path = tdir / csv_name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        tex = _to_latex_booktabs(df, caption=caption, label=label)
        meta_line = (
            f"% generated_at_utc={metadata['generated_at_utc']} "
            f"data_version={metadata['data_version']} "
            f"config_version={metadata['config_version']} "
            f"git_commit_hash={metadata['git_commit_hash']}\n"
        )
        tex_path = tdir / csv_name.replace(".csv", ".tex")
        tex_path.write_text(meta_line + tex, encoding="utf-8")
        generated.append(str(tex_path))

    md = Path(rdir / "summary.md")
    lines = [
        "# Experiment Summary",
        "",
        f"- generated_at_utc: {metadata['generated_at_utc']}",
        f"- data_version: {metadata['data_version']}",
        f"- config_version: {metadata['config_version']}",
        f"- git_commit_hash: {metadata['git_commit_hash']}",
        "",
        "## Exported LaTeX Tables",
    ]
    for p in generated:
        lines.append(f"- {p}")
    md.write_text("\n".join(lines), encoding="utf-8")

    print(f"Exported {len(generated)} LaTeX tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
