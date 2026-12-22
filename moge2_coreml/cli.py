"""Unified CLI entrypoint for moge2-coreml."""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"

_SUBCOMMANDS = {
    "export": _SCRIPTS_DIR / "export_moge_coreml.py",
    "compress": _SCRIPTS_DIR / "compress_moge_coreml.py",
    "evaluate": _SCRIPTS_DIR / "evaluate_moge_coreml.py",
    "bench": _SCRIPTS_DIR / "bench_compressed.py",
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in _SUBCOMMANDS:
        # Pass everything after the subcommand (including --help) to the script.
        return _run(_SUBCOMMANDS[argv[0]], argv[1:])
    parser = argparse.ArgumentParser(
        prog="moge2-coreml",
        description="Convert, compress, evaluate, and benchmark MoGe-2 Core ML models.",
    )
    parser.add_argument(
        "command",
        choices=sorted(_SUBCOMMANDS.keys()),
        help="Subcommand to run",
    )
    args, rest = parser.parse_known_args(argv)
    return _run(_SUBCOMMANDS[args.command], rest)


def _run(script_path: Path, rest: list[str]) -> int:
    if not script_path.exists():
        raise SystemExit(f"Script not found: {script_path}")
    old_argv = sys.argv
    try:
        sys.argv = [str(script_path), *rest]
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = old_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
