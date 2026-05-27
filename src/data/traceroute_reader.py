"""Read raw traceroute JSONL logs into structured observation records."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

HOP_RE = re.compile(r"^\s*(\d+)\s+(.*)$")
IP_RE = re.compile(r"(\d+\.\d+\.\d+\.\d+)")
RTT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ms")
DST_IP_RE = re.compile(r"traceroute to .*?\((\d+\.\d+\.\d+\.\d+)\)")


@dataclass
class ParsedHop:
    hop_index: int
    ip: str | None
    rtt_ms: float | None
    is_missing: bool


def parse_hop_line(line: str) -> ParsedHop | None:
    m = HOP_RE.match(line)
    if not m:
        return None
    hop_idx = int(m.group(1))
    rest = m.group(2).strip()
    if not rest or rest == "*":
        return ParsedHop(hop_index=hop_idx, ip=None, rtt_ms=None, is_missing=True)
    ip_match = IP_RE.search(rest)
    if not ip_match:
        # Lines like "traceroute: wrote ..." should be ignored.
        return None
    ip = ip_match.group(1)
    rtt_match = RTT_RE.search(rest)
    rtt_ms = float(rtt_match.group(1)) if rtt_match else None
    return ParsedHop(hop_index=hop_idx, ip=ip, rtt_ms=rtt_ms, is_missing=False)


def parse_resolved_ip(stderr_text: str) -> str | None:
    m = DST_IP_RE.search(stderr_text or "")
    return m.group(1) if m else None


def parse_traceroute_stdout(stdout_text: str) -> list[ParsedHop]:
    hops: list[ParsedHop] = []
    for line in (stdout_text or "").splitlines():
        parsed = parse_hop_line(line)
        if parsed is not None:
            hops.append(parsed)
    return hops


def iter_raw_records(log_dir: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(log_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def build_observations_df(log_dir: str | Path, parse_only_status_ok: bool = True) -> pd.DataFrame:
    records = iter_raw_records(log_dir)
    out: list[dict[str, Any]] = []

    for rec in records:
        status = rec.get("status")
        if parse_only_status_ok and status != "ok":
            continue

        stdout = rec.get("stdout", "")
        stderr = rec.get("stderr", "")
        hops = parse_traceroute_stdout(stdout)
        ip_path = [h.ip for h in hops if h.ip]
        rtt_path = [h.rtt_ms for h in hops if h.ip and h.rtt_ms is not None]

        out.append(
            {
                "timestamp_utc": pd.to_datetime(rec.get("timestamp_utc"), utc=True),
                "cycle_id": rec.get("cycle_id"),
                "destination": rec.get("domain"),
                "status": status,
                "returncode": rec.get("returncode"),
                "duration_seconds": rec.get("duration_seconds"),
                "resolved_ip": parse_resolved_ip(stderr),
                "hops": [h.__dict__ for h in hops],
                "ip_path": ip_path,
                "rtt_path": rtt_path,
                "raw_stderr": stderr,
            }
        )

    df = pd.DataFrame(out)
    if df.empty:
        return df

    df = df.sort_values(["timestamp_utc", "destination"]).reset_index(drop=True)
    cycle_order = (
        df[["cycle_id", "timestamp_utc"]]
        .drop_duplicates()
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    cycle_order["cycle_order"] = cycle_order.index.astype(int)
    df = df.merge(cycle_order, on=["cycle_id", "timestamp_utc"], how="left")
    return df
