#!/usr/bin/env python3
"""Build cleaned dataset from raw traceroute logs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

import pandas as pd

from src.data.ip_asn import IPASNMapper
from src.data.path_cleaner import clean_asn_path, path_signature
from src.data.traceroute_reader import build_observations_df
from src.utils.config import load_config
from src.utils.io import ensure_dir, write_json, write_parquet
from src.utils.metadata import build_run_metadata
from src.utils.randomness import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    return p.parse_args()


def _first_hop_asn(path: list[str]) -> str | None:
    if not path:
        return None
    for asn in path:
        if asn != "AS_PRIVATE":
            return asn
    return None


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))

    logs_dir = cfg["paths"]["traceroute_logs_dir"]
    out_dir = Path(cfg["paths"]["processed_dir"])
    ensure_dir(out_dir)

    df = build_observations_df(logs_dir, parse_only_status_ok=cfg["dataset"].get("parse_only_status_ok", True))
    if df.empty:
        raise RuntimeError("No observations parsed from traceroute logs.")

    mapper = IPASNMapper(
        out_dir / "ip_asn_cache.json",
        prefix_overrides=cfg["dataset"].get("asn_prefix_overrides", {}),
    )

    as_paths = []
    asn_rtt_pairs_col = []
    for _, row in df.iterrows():
        hops = row.get("hops", [])
        asn_seq = []
        pairs = []
        for h in hops:
            ip = h.get("ip")
            rtt = h.get("rtt_ms")
            asn = mapper.map_ip(ip)
            if asn is None:
                continue
            asn_seq.append(asn)
            if rtt is not None:
                pairs.append({"asn": asn, "rtt_ms": float(rtt)})
        cleaned = clean_asn_path(asn_seq, min_len=int(cfg["dataset"]["min_path_len"]))
        as_paths.append(cleaned)
        asn_rtt_pairs_col.append(pairs)

    mapper.save()

    df["as_path"] = as_paths
    df["asn_rtt_pairs"] = asn_rtt_pairs_col
    df["path_signature"] = df["as_path"].apply(path_signature)
    df["path_length"] = df["as_path"].apply(len)

    num_before_filters = int(len(df))
    df = df[df["path_length"] >= int(cfg["dataset"]["min_path_len"])].reset_index(drop=True)
    num_after_len_filter = int(len(df))

    required_first_hop_asn = cfg["dataset"].get("required_first_hop_asn")
    df["first_hop_asn"] = df["as_path"].apply(_first_hop_asn)
    first_hop_counts = df["first_hop_asn"].value_counts(dropna=True)
    first_hop_top10 = {str(k): int(v) for k, v in first_hop_counts.head(10).items()}

    if required_first_hop_asn:
        required_first_hop_asn = str(required_first_hop_asn)
        df = df[df["first_hop_asn"] == required_first_hop_asn].reset_index(drop=True)
    num_after_first_hop_filter = int(len(df))

    if "first_hop_asn" in df.columns:
        df = df.drop(columns=["first_hop_asn"])

    write_parquet(df, out_dir / "observations.parquet")

    stats = {
        "num_raw_parsed": num_before_filters,
        "num_after_min_path_filter": num_after_len_filter,
        "num_after_first_hop_filter": num_after_first_hop_filter,
        "required_first_hop_asn": required_first_hop_asn,
        "first_hop_asn_top10_before_filter": first_hop_top10,
        "num_observations": int(len(df)),
        "num_destinations": int(df["destination"].nunique()),
        "time_min": str(df["timestamp_utc"].min()),
        "time_max": str(df["timestamp_utc"].max()),
        "metadata": build_run_metadata(cfg, cwd="."),
    }
    write_json(out_dir / "dataset_stats.json", stats)

    print(f"Saved observations to {out_dir / 'observations.parquet'}")
    print(
        f"filters: parsed={num_before_filters}, "
        f"after_min_path={num_after_len_filter}, "
        f"after_first_hop={num_after_first_hop_filter}, "
        f"required_first_hop_asn={required_first_hop_asn}"
    )
    if required_first_hop_asn and num_after_first_hop_filter == 0:
        print(f"warning: first_hop_asn filter matched no samples; top10 before filter={first_hop_top10}")
        print("hint: check dataset.asn_prefix_overrides and whether required_first_hop_asn exists in logs.")
    print(f"destinations={stats['num_destinations']} observations={stats['num_observations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
