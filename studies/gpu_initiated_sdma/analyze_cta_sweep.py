#!/usr/bin/env python3
"""Summarize the physical payload and timing from a GI-SDMA CTA sweep."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


AGGREGATE_RE = re.compile(
    r"Aggregate \(CPU\)\s*,\s*([0-9.]+) GB/s\s*,\s*([0-9.]+) ms"
)
TRANSFER_RE = re.compile(
    r"^\s*Transfer\s+\d+\s*,\s*([0-9.]+) GB/s\s*,\s*([0-9.]+) ms"
)
PERCENTILE_RE = re.compile(
    r"^\s*p(50|95|99)\s*,\s*([0-9.]+) GB/s\s*,\s*([0-9.]+) ms"
)
LAUNCH_RE = re.compile(
    r"\[ANVIL\] launch source=(\d+) mode=(edge|cta) work_items=(\d+) "
    r"kernel_launches=(\d+) threads=(\d+) engines=([0-9,]+)"
)


def fmt(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def parse_log(path: Path) -> dict[str, object]:
    result: dict[str, object] = {
        "cpu_ms": None,
        "reported_cpu_gbps": None,
        "transfer_gbps": [],
        "transfer_ms": [],
        "percentiles": {50: [], 95: [], 99: []},
        "launches": [],
        "validation_passes": 0,
        "validation_failed": False,
    }
    if not path.exists():
        return result

    for line in path.read_text(errors="replace").splitlines():
        match = AGGREGATE_RE.search(line)
        if match:
            result["reported_cpu_gbps"] = float(match.group(1))
            result["cpu_ms"] = float(match.group(2))
            continue
        match = TRANSFER_RE.search(line)
        if match:
            result["transfer_gbps"].append(float(match.group(1)))
            result["transfer_ms"].append(float(match.group(2)))
            continue
        match = PERCENTILE_RE.search(line)
        if match:
            result["percentiles"][int(match.group(1))].append(
                float(match.group(3))
            )
            continue
        match = LAUNCH_RE.search(line)
        if match:
            result["launches"].append(
                {
                    "source": int(match.group(1)),
                    "mode": match.group(2),
                    "work_items": int(match.group(3)),
                    "kernel_launches": int(match.group(4)),
                    "threads": int(match.group(5)),
                    "engines": [int(value) for value in match.group(6).split(",")],
                }
            )
            continue
        if "Validation:" in line and "PASS" in line:
            result["validation_passes"] += 1
        if "Validation:" in line and ("FAIL" in line or "ERROR" in line):
            result["validation_failed"] = True
    return result


def launch_check(
    launches: list[dict[str, object]], impl: str, pattern: str, active_sources: int
) -> tuple[str, str, str, str]:
    if impl == "dma":
        return "N/A", "N/A", "N/A", "N/A"
    if len(launches) != active_sources:
        return "FAIL", "N/A", "N/A", "N/A"

    expected_items = 7 if pattern in {"broadcast", "alltoall"} else 1
    expected_launches = 1 if impl == "cta" else expected_items
    valid = True
    mappings: list[str] = []
    for entry in sorted(launches, key=lambda item: int(item["source"])):
        engines = entry["engines"]
        valid &= entry["mode"] == impl
        valid &= entry["work_items"] == expected_items
        valid &= entry["kernel_launches"] == expected_launches
        valid &= len(engines) == expected_items
        if expected_items == 7:
            valid &= len(set(engines)) == 7
        mappings.append(
            f"G{entry['source']}:" + ",".join(str(engine) for engine in engines)
        )
    return (
        "PASS" if valid else "FAIL",
        str(sum(int(entry["kernel_launches"]) for entry in launches)),
        str(max(int(entry["work_items"]) for entry in launches)),
        ";".join(mappings),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()

    manifest = args.result_dir / "manifest.tsv"
    status_file = args.result_dir / "status.tsv"
    status: dict[str, tuple[int, int]] = {}
    if status_file.exists():
        with status_file.open(newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                status[row["case"]] = (int(row["exit_status"]), int(row["timed_out"]))

    columns = [
        "case", "impl", "pattern", "size", "queues", "rep", "iterations",
        "warmups", "exit_status", "timed_out", "validation", "cpu_ms",
        "physical_cpu_gbps", "per_source_gbps", "per_edge_gbps",
        "event_max_ms", "event_sum_gbps", "cpu_event_overlap_ratio",
        "event_p50_ms", "event_p95_ms", "event_p99_ms", "launch_check",
        "kernel_launches", "work_items_per_source", "engine_mapping",
    ]
    rows: list[dict[str, str]] = []
    with manifest.open(newline="") as stream:
        for case in csv.DictReader(stream, delimiter="\t"):
            parsed = parse_log(args.result_dir / "raw" / f"{case['case']}.log")
            exit_status, timed_out = status.get(case["case"], (999, 0))
            edge_count = int(case["edge_count"])
            active_sources = int(case["active_sources"])
            logical_transfers = int(case["logical_transfers"])
            size_bytes = int(case["size_bytes"])
            cpu_ms = parsed["cpu_ms"]
            physical_gbps = None
            if cpu_ms is not None and cpu_ms > 0:
                physical_gbps = edge_count * size_bytes / (cpu_ms * 1_000_000.0)
            event_sum = None
            if parsed["transfer_gbps"]:
                event_sum = (
                    sum(parsed["transfer_gbps"]) * edge_count / logical_transfers
                )
            overlap = None
            if physical_gbps is not None and event_sum:
                overlap = physical_gbps / event_sum
            validation = "FAIL"
            if (
                exit_status == 0
                and not parsed["validation_failed"]
                and parsed["validation_passes"] == edge_count
            ):
                validation = "PASS"
            launch_valid, launch_count, work_items, mapping = launch_check(
                parsed["launches"], case["impl"], case["pattern"], active_sources
            )
            percentile = {
                value: max(parsed["percentiles"][value])
                if parsed["percentiles"][value]
                else None
                for value in (50, 95, 99)
            }
            rows.append(
                {
                    "case": case["case"],
                    "impl": case["impl"],
                    "pattern": case["pattern"],
                    "size": case["size"],
                    "queues": case["queues"],
                    "rep": case["rep"],
                    "iterations": case["iterations"],
                    "warmups": case["warmups"],
                    "exit_status": str(exit_status),
                    "timed_out": str(timed_out),
                    "validation": validation,
                    "cpu_ms": fmt(cpu_ms),
                    "physical_cpu_gbps": fmt(physical_gbps),
                    "per_source_gbps": fmt(
                        physical_gbps / active_sources if physical_gbps is not None else None
                    ),
                    "per_edge_gbps": fmt(
                        physical_gbps / edge_count if physical_gbps is not None else None
                    ),
                    "event_max_ms": fmt(
                        max(parsed["transfer_ms"]) if parsed["transfer_ms"] else None
                    ),
                    "event_sum_gbps": fmt(event_sum),
                    "cpu_event_overlap_ratio": fmt(overlap),
                    "event_p50_ms": fmt(percentile[50]),
                    "event_p95_ms": fmt(percentile[95]),
                    "event_p99_ms": fmt(percentile[99]),
                    "launch_check": launch_valid,
                    "kernel_launches": launch_count,
                    "work_items_per_source": work_items,
                    "engine_mapping": mapping,
                }
            )

    output = args.result_dir / "summary.tsv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    failures = [
        row for row in rows
        if row["exit_status"] != "0"
        or row["validation"] != "PASS"
        or row["launch_check"] == "FAIL"
    ]
    print(f"Wrote {output} ({len(rows)} cases, {len(failures)} failed checks)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
