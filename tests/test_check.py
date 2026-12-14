from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import unittest
from unittest.mock import patch

import check


class CheckGateTest(unittest.TestCase):
    def test_default_runs_fast_subset_in_parallel(self) -> None:
        steps = dict(check.build_steps(full=False, workers=4))
        self.assertEqual(list(steps), ["lint", "source size", "tests"])
        self.assertEqual(steps["lint"], [sys.executable, "-m", "ruff", "check", "."])
        self.assertEqual(
            steps["tests"],
            [sys.executable, "-m", "pytest", "tests", "-q", "-m", "not slow", "-n", "4"],
        )

    def test_full_serial_run_drops_marker_and_workers(self) -> None:
        steps = dict(check.build_steps(full=True, workers=0))
        self.assertEqual(steps["tests"], [sys.executable, "-m", "pytest", "tests", "-q"])

    def test_stops_at_first_failing_step(self) -> None:
        results = [subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 1)]
        stderr = io.StringIO()
        with patch.object(check.subprocess, "run", side_effect=results) as run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            self.assertEqual(check.main([]), 1)
        self.assertEqual(run.call_count, 2)
        self.assertIn("source size failed", stderr.getvalue())

    def test_returns_zero_when_every_step_passes(self) -> None:
        with patch.object(check.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(["--full"]), 0)
        self.assertEqual(run.call_count, 3)
