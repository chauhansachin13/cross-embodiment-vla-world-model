"""CPU-only tests for seeding, run records and training-log parsing."""

import random
from pathlib import Path

import numpy as np
import pytest

from xvla.utils import repro
from xvla.utils.logparse import parse_train_line, parse_train_log, summarize_train_records

LINE = (
    "INFO 2026-12-07 10:11:12 ot_train.py:907 step:200 smpl:2K ep:9 epch:0.07 loss:0.512 grdn:3.412 "
    "lr:1.0e-04 data_s:0.012 prep_s:0.003 updt_s:0.456 step_s:0.470 smp/s:17 mem_gb:9.12"
)


def draw() -> list[float]:
    values = [random.random(), float(np.random.rand())]
    try:
        import torch
    except ImportError:
        return values
    values.append(float(torch.rand(1)))
    return values


def test_set_seed_repeats_python_numpy_and_torch():
    repro.set_seed(123)
    first = draw()
    repro.set_seed(123)
    second = draw()
    repro.set_seed(124)
    third = draw()
    assert first == second
    assert first != third


def test_git_info_inside_and_outside_a_repo(tmp_path, monkeypatch):
    info = repro.git_info(Path(__file__).resolve().parents[1])
    assert set(info) == {"commit", "branch", "dirty"}
    if info["commit"] is not None:
        assert len(info["commit"]) == 40
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert repro.git_info(tmp_path)["commit"] is None


def test_package_info():
    assert repro.package_info("numpy")["version"] == np.__version__
    assert repro.package_info("surely-not-an-installed-package")["version"] is None


def test_run_info_round_trip(tmp_path):
    info = repro.collect_run_info(
        run_id="r1",
        stage=0,
        config={"train": {"steps": 10}},
        seed=5,
        datasets=[{"repo_id": "lerobot/libero", "revision": "abc"}],
        repo_dir=tmp_path,
    )
    path = repro.write_json(tmp_path / "nested" / "run_info.json", info)
    back = repro.read_json(path)
    assert back["seed"] == 5
    assert back["config"] == {"train": {"steps": 10}}
    assert back["datasets"][0]["revision"] == "abc"
    assert set(back["packages"]) == set(repro.TRACKED_PACKAGES)
    assert "python" in back["hardware"]


def test_parse_one_metrics_line():
    record = parse_train_line(LINE)
    assert record is not None
    assert record["step_printed"] == "200"
    assert record["epochs"] == 0.07
    metrics = record["metrics"]
    assert metrics["loss"] == 0.512
    assert metrics["lr"] == 1.0e-04
    assert metrics["smp/s"] == 17.0
    assert metrics["mem_gb"] == 9.12


def test_other_lines_are_ignored():
    assert parse_train_line("INFO 2026-12-07 10:11:12 ot_train.py:600 Creating dataset") is None
    assert parse_train_line("Training:  50%|#####     | 100/200 [00:30<00:30,  3.3step/s]") is None


def test_steps_come_from_line_order():
    lines = [LINE.replace("step:200", f"step:{printed}") for printed in ("1K", "2K", "3K")]
    records = parse_train_log(["noise"] + lines, log_freq=1000)
    assert [r["step"] for r in records] == [1000, 2000, 3000]


def test_printed_step_must_match_line_order():
    lines = [LINE.replace("step:200", "step:100"), LINE.replace("step:200", "step:300")]
    with pytest.raises(ValueError):
        parse_train_log(lines, log_freq=100)


def test_summary_uses_logged_values_only():
    lines = [
        LINE.replace("step:200", "step:100"),
        LINE.replace("step:200", "step:200").replace("loss:0.512", "loss:0.250").replace("mem_gb:9.12", "mem_gb:9.50"),
    ]
    summary = summarize_train_records(parse_train_log(lines, log_freq=100))
    assert summary["logged_points"] == 2
    assert summary["first_logged_loss"] == 0.512
    assert summary["last_logged_loss"] == 0.25
    assert summary["last_logged_step"] == 200
    assert summary["max_logged_mem_gb"] == 9.5
    assert summary["mean_logged_updt_s"] == pytest.approx(0.456)
    assert summarize_train_records([]) == {"logged_points": 0}
