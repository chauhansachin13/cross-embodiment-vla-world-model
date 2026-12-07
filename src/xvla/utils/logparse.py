"""Read LeRobot's training log lines into numbers.

A LeRobot training log line looks like:

    INFO 2026-12-07 10:11:12 ot_train.py:907 step:200 smpl:2K ep:9 epch:0.07 loss:0.512 grdn:3.412
    lr:1.0e-04 data_s:0.012 prep_s:0.003 updt_s:0.456 step_s:0.470 smp/s:17 mem_gb:9.12

Each metric is the average over the last `log_freq` steps, printed with LeRobot's own precision.
LeRobot prints the step count in short form above 999 (for example `2K`), so the exact step is
taken from the line's position (k-th logged line = step k * log_freq) and checked against the
printed value whenever that value is exact. Values are kept as printed; nothing is estimated.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

_STEP_LINE = re.compile(
    r"\bstep:(?P<step>\S+) smpl:(?P<smpl>\S+) ep:(?P<ep>\S+) epch:(?P<epch>\S+)(?P<rest>.*)$"
)
_METRIC = re.compile(r"(\S+?):(\S+)")


def _to_float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def parse_train_line(line: str) -> dict[str, Any] | None:
    """Return the metrics of one training log line, or None if the line is not a metrics line."""
    match = _STEP_LINE.search(line.rstrip("\n"))
    if match is None:
        return None
    metrics: dict[str, float] = {}
    for name, value in _METRIC.findall(match.group("rest")):
        number = _to_float(value)
        if number is not None:
            metrics[name] = number
    if "loss" not in metrics:
        return None
    return {
        "step_printed": match.group("step"),
        "samples_printed": match.group("smpl"),
        "epochs": _to_float(match.group("epch")),
        "metrics": metrics,
    }


def parse_train_log(lines: Iterable[str], log_freq: int, first_step: int = 0) -> list[dict[str, Any]]:
    """Parse all metrics lines and attach the exact step of each one."""
    if log_freq <= 0:
        raise ValueError("log_freq must be positive")
    records: list[dict[str, Any]] = []
    for line in lines:
        record = parse_train_line(line)
        if record is None:
            continue
        step = first_step + log_freq * (len(records) + 1)
        printed = record["step_printed"]
        if printed.isdigit() and int(printed) != step:
            raise ValueError(f"Log line says step {printed}, but its position gives step {step}")
        record["step"] = step
        records.append(record)
    return records


def summarize_train_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """First and last logged values, plus the maximum of the logged peak GPU memory."""
    if not records:
        return {"logged_points": 0}
    first, last = records[0], records[-1]
    memory = [r["metrics"]["mem_gb"] for r in records if "mem_gb" in r["metrics"]]
    update_s = [r["metrics"]["updt_s"] for r in records if "updt_s" in r["metrics"]]
    step_s = [r["metrics"]["step_s"] for r in records if "step_s" in r["metrics"]]
    return {
        "logged_points": len(records),
        "first_logged_step": first["step"],
        "first_logged_loss": first["metrics"]["loss"],
        "last_logged_step": last["step"],
        "last_logged_loss": last["metrics"]["loss"],
        "max_logged_mem_gb": max(memory) if memory else None,
        "mean_logged_updt_s": sum(update_s) / len(update_s) if update_s else None,
        "mean_logged_step_s": sum(step_s) / len(step_s) if step_s else None,
    }
