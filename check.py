"""Run the local validation gate: lint, source-size cap and tests.

CI is out of scope for this repository (see AGENTS.md), so this is the single
command to run before committing. It stops at the first failing step and exits
non-zero.

Usage::

    python check.py           # ruff, size cap, fast tests (-m "not slow" -n 4)
    python check.py --full    # same, but the whole test suite
    python check.py -n 0      # run tests serially (no pytest-xdist)

Report bundles are validated separately with
``python verify_index_portability.py <report_dir>``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build_steps(*, full: bool, workers: int) -> list[tuple[str, list[str]]]:
    tests = [sys.executable, "-m", "pytest", "tests", "-q"]
    if not full:
        tests += ["-m", "not slow"]
    if workers > 0:
        tests += ["-n", str(workers)]
    return [
        ("lint", [sys.executable, "-m", "ruff", "check", "."]),
        ("source size", [sys.executable, "check_source_size.py"]),
        ("tests", tests),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run lint, the source-size cap and tests.")
    parser.add_argument("--full", action="store_true", help="Run the whole test suite, not only -m 'not slow'.")
    parser.add_argument("-n", "--workers", type=int, default=4, help="pytest-xdist workers; 0 runs serially.")
    args = parser.parse_args(argv)

    for name, command in build_steps(full=args.full, workers=args.workers):
        print(f"==> {name}: {' '.join(command)}", flush=True)
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            print(f"check.py: {name} failed", file=sys.stderr)
            return 1
    print("check.py: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
