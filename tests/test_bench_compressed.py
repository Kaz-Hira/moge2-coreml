"""Tests for bench_compressed CLI argument handling and step completion."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_compressed as bench


def test_parse_args_defaults():
    args = bench.parse_args(["--model", "M3"])
    assert args.model == "M3"
    assert args.frames == 50


def test_step_already_done_accuracy_arkit_only():
    args = bench.parse_args(["--model", "M3"])
    entry = {"accuracy": {"arkit": {"frames": 50}}}
    assert bench.step_already_done(entry, "accuracy", args) is True
    assert bench.step_already_done({"accuracy": {"arkit": {"frames": 10}}}, "accuracy", args) is False
