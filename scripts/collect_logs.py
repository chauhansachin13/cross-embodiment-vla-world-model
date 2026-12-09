#!/usr/bin/env python
"""Copy the small log files of finished runs into results/logs/<stage>/, rebuild the results
table from them and print a checksummed bundle of both.

The bundle carries logs and the generated table from a Colab or Kaggle notebook to the repository unchanged:
it is the base64 text of a .tar.gz plus the archive's SHA-256, checked again after decoding (see
docs/notebooks.md). Checkpoints and full console logs stay in the notebook output; only the files
make_tables.py reads are copied.

Usage:
    python scripts/collect_logs.py --runs /content/runs/stage0 --stage stage0 [--bundle]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import shutil
import sys
import tarfile
import textwrap
from pathlib import Path

import make_tables

ROOT = Path(__file__).resolve().parents[1]
STAGE_FILES = ("dataset_report.json", "sim_check.json", "generated_summary.json")
RUN_FILES = ("run_info.json", "command.txt", "train_summary.json", "train_metrics.jsonl")
EVAL_FILES = ("eval_summary.json", "command.txt")


def copy_logs(runs: Path, dest: Path) -> list[Path]:
    copied = []

    def copy(src: Path, dst: Path) -> None:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(dst)

    for name in STAGE_FILES:
        copy(runs / name, dest / name)
    for info in sorted(runs.glob("*/run_info.json")):
        run = info.parent
        for name in RUN_FILES:
            copy(run / name, dest / "runs" / run.name / name)
        for eval_dir in sorted(p for p in (run / "eval").glob("*") if p.is_dir()):
            for name in EVAL_FILES:
                copy(eval_dir / name, dest / "runs" / run.name / "eval" / eval_dir.name / name)
    return copied


def make_bundle(results: Path, files: list[Path]) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in sorted(files):
            tar.add(path, arcname=str(path.relative_to(results)))
    data = buffer.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="the stage's runs folder in the notebook")
    parser.add_argument("--stage", required=True, help="e.g. stage0")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--bundle", action="store_true", help="print the base64 bundle with its SHA-256")
    opts = parser.parse_args()

    logs = opts.results / "logs"
    files = copy_logs(opts.runs, logs / opts.stage)
    if not files:
        print(f"No log files found under {opts.runs}", file=sys.stderr)
        return 1
    if make_tables.main(["--logs", str(logs), "--out", str(opts.results)]) != 0:
        return 1
    table = opts.results / f"{opts.stage}.md"
    if table.exists():
        files.append(table)
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{digest}  {path.relative_to(opts.results)}")
    if opts.bundle:
        data, digest = make_bundle(opts.results, files)
        print(f"\n===== BEGIN LOG BUNDLE {opts.stage} sha256={digest} bytes={len(data)} =====")
        print("\n".join(textwrap.wrap(base64.b64encode(data).decode("ascii"), 76)))
        print(f"===== END LOG BUNDLE {opts.stage} =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
