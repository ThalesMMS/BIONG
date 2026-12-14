from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import check_source_size


class CheckSourceSizeTest(unittest.TestCase):
    def _write(self, directory: Path, name: str, line_count: int) -> Path:
        path = directory / name
        path.write_text("".join(f"x{i} = {i}\n" for i in range(line_count)), encoding="utf-8")
        return path

    def test_tracked_files_are_within_cap(self) -> None:
        root = Path(check_source_size.__file__).resolve().parent
        sizes = check_source_size.measure(check_source_size.tracked_python_files(root))
        self.assertTrue(sizes)
        self.assertEqual(check_source_size.over_limit(sizes, check_source_size.DEFAULT_LIMIT), [])
        self.assertIn(root / "spider_cortex_sim" / "__main__.py", {size.path for size in sizes})

    def test_over_limit_fixture_fails_with_path_and_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            over = self._write(tmp, "too_big.py", 2001)
            ok = self._write(tmp, "fine.py", 2000)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = check_source_size.main([str(over), str(ok)])
            output = buffer.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("FAIL: 1 file(s) exceed 2000 lines", output)
        self.assertIn("too_big.py: 2001 lines (+1)", output)
        self.assertIn("2000 lines       0 remaining", output)

    def test_boundary_file_passes_and_reports_remaining_room(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            path = self._write(tmp, "boundary.py", 1990)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = check_source_size.main([str(path), "--limit", "2000"])
            output = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("PASS", output)
        self.assertIn("10 remaining", output)

    def test_untracked_files_are_not_included_in_tracked_listing(self) -> None:
        root = Path(check_source_size.__file__).resolve().parent
        tracked = check_source_size.tracked_python_files(root)
        self.assertFalse(any(".venv" in path.parts or "venv" in path.parts for path in tracked))


if __name__ == "__main__":
    unittest.main()
