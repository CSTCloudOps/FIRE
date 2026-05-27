#!/usr/bin/env python3
"""
Periodically traceroute a list of domains and save results.
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


RUNNING = True


@dataclass
class Config:
    domains_file: Path
    output_dir: Path
    interval_seconds: int
    workers: int
    traceroute_cmd: str
    max_hops: int
    probes_per_hop: int
    wait_seconds: int
    trace_timeout_seconds: int
    once: bool


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="Traceroute top websites every N seconds and append results to JSONL logs."
    )
    parser.add_argument(
        "--domains-file",
        type=Path,
        default=Path("top50_domains.txt"),
        help="Path to a file that contains one domain per line.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("traceroute_logs"),
        help="Directory used to store output logs.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=300,
        help="Collection interval. 300 means every 5 minutes.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Number of concurrent traceroute tasks.",
    )
    parser.add_argument(
        "--traceroute-cmd",
        default="traceroute",
        help="Traceroute command executable name.",
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=20,
        help="Maximum hops for traceroute (-m).",
    )
    parser.add_argument(
        "--probes-per-hop",
        type=int,
        default=1,
        help="Probes per hop for traceroute (-q).",
    )
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=1,
        help="Wait per probe in seconds for traceroute (-w).",
    )
    parser.add_argument(
        "--trace-timeout-seconds",
        type=int,
        default=45,
        help="Per-domain process timeout in seconds.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one round only, then exit.",
    )
    args = parser.parse_args()

    if args.interval_seconds < 1:
        parser.error("--interval-seconds must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.max_hops < 1:
        parser.error("--max-hops must be >= 1")
    if args.probes_per_hop < 1:
        parser.error("--probes-per-hop must be >= 1")
    if args.wait_seconds < 1:
        parser.error("--wait-seconds must be > 0")
    if args.trace_timeout_seconds < 1:
        parser.error("--trace-timeout-seconds must be >= 1")

    return Config(
        domains_file=args.domains_file,
        output_dir=args.output_dir,
        interval_seconds=args.interval_seconds,
        workers=args.workers,
        traceroute_cmd=args.traceroute_cmd,
        max_hops=args.max_hops,
        probes_per_hop=args.probes_per_hop,
        wait_seconds=args.wait_seconds,
        trace_timeout_seconds=args.trace_timeout_seconds,
        once=args.once,
    )


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def now_local_compact() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_domains(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Domain file not found: {path}")

    domains: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        domains.append(clean)

    deduped = list(dict.fromkeys(domains))
    return deduped


def run_single_trace(domain: str, cfg: Config, cycle_id: str) -> dict:
    cmd = [
        cfg.traceroute_cmd,
        "-n",
        "-m",
        str(cfg.max_hops),
        "-q",
        str(cfg.probes_per_hop),
        "-w",
        str(cfg.wait_seconds),
        domain,
    ]
    started = time.monotonic()

    record: dict = {
        "timestamp_utc": now_utc_iso(),
        "cycle_id": cycle_id,
        "domain": domain,
        "command": cmd,
    }

    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=cfg.trace_timeout_seconds,
            check=False,
        )
        duration = round(time.monotonic() - started, 3)
        record.update(
            {
                "status": "ok" if completed.returncode == 0 else "error",
                "returncode": completed.returncode,
                "duration_seconds": duration,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
    except subprocess.TimeoutExpired as exc:
        duration = round(time.monotonic() - started, 3)
        record.update(
            {
                "status": "timeout",
                "returncode": None,
                "duration_seconds": duration,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or f"Timeout after {cfg.trace_timeout_seconds}s",
            }
        )
    except Exception as exc:  # noqa: BLE001
        duration = round(time.monotonic() - started, 3)
        record.update(
            {
                "status": "exception",
                "returncode": None,
                "duration_seconds": duration,
                "stdout": "",
                "stderr": f"{type(exc).__name__}: {exc}",
            }
        )
    return record


def write_record(log_path: Path, record: dict) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")


def collect_cycle(domains: list[str], cfg: Config) -> tuple[int, int, Path]:
    cycle_id = now_local_compact()
    day_file = datetime.now().strftime("traceroute_%Y%m%d.jsonl")
    log_path = cfg.output_dir / day_file

    ok_count = 0
    total = len(domains)

    with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
        futures = [pool.submit(run_single_trace, d, cfg, cycle_id) for d in domains]
        for future in as_completed(futures):
            rec = future.result()
            write_record(log_path, rec)
            if rec.get("status") == "ok":
                ok_count += 1

    return ok_count, total, log_path


def signal_handler(_sig: int, _frame: object) -> None:
    global RUNNING
    RUNNING = False


def main() -> int:
    cfg = parse_args()

    if shutil.which(cfg.traceroute_cmd) is None:
        print(
            f"Error: traceroute command not found: {cfg.traceroute_cmd}",
            file=sys.stderr,
        )
        return 1

    try:
        domains = load_domains(cfg.domains_file)
    except Exception as exc:  # noqa: BLE001
        print(f"Error loading domains: {exc}", file=sys.stderr)
        return 1

    if not domains:
        print("Error: no domains found.", file=sys.stderr)
        return 1

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print(
        "Start traceroute logger "
        f"(domains={len(domains)}, interval={cfg.interval_seconds}s, workers={cfg.workers})."
    )
    print(f"Output directory: {cfg.output_dir.resolve()}")

    next_run = time.monotonic()
    while RUNNING:
        cycle_start = time.monotonic()
        local_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{local_time}] cycle started")

        ok_count, total_count, log_path = collect_cycle(domains, cfg)
        elapsed = round(time.monotonic() - cycle_start, 2)
        local_time_end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{local_time_end}] cycle done: {ok_count}/{total_count} ok, "
            f"elapsed={elapsed}s, log={log_path}"
        )

        if cfg.once:
            break

        next_run += cfg.interval_seconds
        sleep_seconds = max(0.0, next_run - time.monotonic())
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
        else:
            # If a cycle is slower than interval, continue immediately and realign schedule.
            next_run = time.monotonic()

    print("Traceroute logger stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
