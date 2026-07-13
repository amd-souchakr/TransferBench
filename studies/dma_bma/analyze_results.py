#!/usr/bin/env python3
"""Convert one or more DMA/BMA study result directories into a case-level CSV."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


EXECUTOR_RE = re.compile(
    r"Executor:\s+(\w+)\s+(\d+)\s*,\s*([0-9.]+) GB/s\s*,\s*"
    r"([0-9.]+) ms\s*,\s*(\d+) bytes\s*,\s*([0-9.]+) GB/s"
)
TRANSFER_RE = re.compile(
    r"Transfer\s+(\d+)\s*,\s*([0-9.]+) GB/s\s*,\s*"
    r"([0-9.]+) ms\s*,\s*(\d+) bytes\s*,\s*(.*?)\s*,?\s*$"
)
PERCENTILE_RE = re.compile(r"p(50|95|99)\s*,\s*([0-9.]+) GB/s\s*,\s*([0-9.]+) ms")
AGGREGATE_RE = re.compile(
    r"Aggregate \(CPU\)\s*,\s*([0-9.]+) GB/s\s*,\s*"
    r"([0-9.]+) ms\s*,\s*(\d+) bytes\s*,\s*Overhead ([0-9.]+) ms"
)


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def parse_raw(path: Path) -> dict[str, object]:
    executor_bw: list[float] = []
    executor_ms: list[float] = []
    transfer_bw: list[float] = []
    transfer_ms: list[float] = []
    percentiles: dict[str, list[float]] = {"50": [], "95": [], "99": []}
    aggregate_bw = aggregate_ms = overhead_ms = None
    aggregate_bytes = None
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        return {"parse_error": "raw log missing"}

    for line in path.read_text(errors="replace").splitlines():
        if "[ERROR]" in line:
            errors.append(line.strip())
        if "[WARN]" in line:
            warnings.append(line.strip())
        match = EXECUTOR_RE.search(line)
        if match:
            executor_bw.append(float(match.group(3)))
            executor_ms.append(float(match.group(4)))
            continue
        match = TRANSFER_RE.search(line)
        if match:
            transfer_bw.append(float(match.group(2)))
            transfer_ms.append(float(match.group(3)))
            continue
        match = PERCENTILE_RE.search(line)
        if match:
            percentiles[match.group(1)].append(float(match.group(3)))
            continue
        match = AGGREGATE_RE.search(line)
        if match:
            aggregate_bw = float(match.group(1))
            aggregate_ms = float(match.group(2))
            aggregate_bytes = int(match.group(3))
            overhead_ms = float(match.group(4))

    return {
        "executor_count": len(executor_bw),
        "transfer_count": len(transfer_bw),
        "executor_bw_sum_gbps": sum(executor_bw) if executor_bw else None,
        "executor_ms_max": max(executor_ms) if executor_ms else None,
        "transfer_bw_sum_gbps": sum(transfer_bw) if transfer_bw else None,
        "transfer_bw_mean_gbps": mean(transfer_bw),
        "transfer_bw_min_gbps": min(transfer_bw) if transfer_bw else None,
        "transfer_bw_max_gbps": max(transfer_bw) if transfer_bw else None,
        "transfer_ms_mean": mean(transfer_ms),
        "p50_ms_mean": mean(percentiles["50"]),
        "p95_ms_mean": mean(percentiles["95"]),
        "p99_ms_mean": mean(percentiles["99"]),
        "aggregate_bw_reported_gbps": aggregate_bw,
        "aggregate_ms": aggregate_ms,
        "aggregate_bytes_reported": aggregate_bytes,
        "overhead_ms": overhead_ms,
        "errors": " | ".join(errors),
        "warnings": " | ".join(warnings),
        "parse_error": "" if aggregate_bw is not None or errors else "aggregate row missing",
    }


def load_tsv(path: Path, key: str) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        return {row[key]: row for row in csv.DictReader(stream, delimiter="\t")}


def collect(run_dir: Path) -> list[dict[str, object]]:
    plans = load_tsv(run_dir / "plan.tsv", "case_id")
    manifests = load_tsv(run_dir / "manifest.tsv", "case_id")
    rows: list[dict[str, object]] = []
    for case_id, manifest in manifests.items():
        plan = plans.get(case_id, {})
        parsed = parse_raw(run_dir / "raw" / f"{case_id}.csv")
        multiplier = int(plan.get("payload_multiplier", "1"))
        cpu_bw = parsed.get("aggregate_bw_reported_gbps")
        event_sum = parsed.get("transfer_bw_sum_gbps")
        parsed["aggregate_bw_effective_gbps"] = (
            float(cpu_bw) * multiplier if cpu_bw is not None else None
        )
        parsed["event_bw_sum_effective_gbps"] = (
            float(event_sum) * multiplier if event_sum is not None else None
        )
        effective_cpu = parsed["aggregate_bw_effective_gbps"]
        effective_event = parsed["event_bw_sum_effective_gbps"]
        parsed["cpu_event_overlap_ratio"] = (
            float(effective_cpu) / float(effective_event)
            if effective_cpu is not None and effective_event not in (None, 0)
            else None
        )
        p50 = parsed.get("p50_ms_mean")
        p99 = parsed.get("p99_ms_mean")
        parsed["p99_p50_ratio"] = (
            float(p99) / float(p50) if p50 not in (None, 0) and p99 is not None else None
        )
        row: dict[str, object] = {
            "run_dir": str(run_dir),
            **plan,
            "exit_status": manifest.get("exit_status", ""),
            "elapsed_seconds": manifest.get("elapsed_seconds", ""),
            **parsed,
        }
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for run_dir in args.run_dirs:
        rows.extend(collect(run_dir))
    if not rows:
        raise SystemExit("no completed cases found")

    preferred = [
        "run_dir", "case_id", "phase", "regime", "family", "executor", "pattern",
        "peers", "bytes", "subexecs", "subiterations", "hw_queues", "use_hsa_dma",
        "payload_multiplier", "replicate", "exit_status", "elapsed_seconds", "definition",
    ]
    remaining = sorted({key for row in rows for key in row} - set(preferred))
    fields = preferred + remaining
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
