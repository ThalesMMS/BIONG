"""Check tracked Python sources against the repository line cap.

AGENTS.md requires every tracked source ``.py`` file to stay at or below
2,000 lines unless the maintainer exempts it. This script lists the tracked
files (via ``git ls-files``), reports the files with the least remaining room,
and exits non-zero when any file exceeds the cap.

Usage::

    python check_source_size.py            # check tracked files, show top 10
    python check_source_size.py --top 20   # show more near-limit files
    python check_source_size.py path.py    # check explicit files instead

Only tracked files are checked, so virtual environments, generated caches and
untracked scratch files never affect the result.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, NamedTuple

DEFAULT_LIMIT = 2000


class SourceSize(NamedTuple):
    path: Path
    lines: int

    def remaining(self, limit: int) -> int:
        return limit - self.lines


def tracked_python_files(root: Path) -> list[Path]:
    """Return tracked ``.py`` files below ``root`` as reported by git."""
    output = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout
    return [root / entry for entry in output.decode("utf-8").split("\0") if entry]


def count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def measure(paths: Iterable[Path]) -> list[SourceSize]:
    return [SourceSize(path, count_lines(path)) for path in paths]


def over_limit(sizes: Iterable[SourceSize], limit: int) -> list[SourceSize]:
    return [size for size in sizes if size.lines > limit]


def format_report(sizes: list[SourceSize], *, limit: int, top: int, root: Path) -> str:
    ordered = sorted(sizes, key=lambda size: size.lines, reverse=True)
    lines = [f"{len(sizes)} tracked Python files checked against a {limit}-line cap."]
    lines.append(f"Least remaining room (top {min(top, len(ordered))}):")
    for size in ordered[:top]:
        try:
            shown = size.path.relative_to(root)
        except ValueError:
            shown = size.path
        marker = "OVER" if size.lines > limit else "ok"
        lines.append(f"  {marker:4s} {size.lines:6d} lines  {size.remaining(limit):6d} remaining  {shown.as_posix()}")
    failures = over_limit(sizes, limit)
    if failures:
        lines.append(f"FAIL: {len(failures)} file(s) exceed {limit} lines:")
        for size in sorted(failures, key=lambda size: size.lines, reverse=True):
            try:
                shown = size.path.relative_to(root)
            except ValueError:
                shown = size.path
            lines.append(f"  {shown.as_posix()}: {size.lines} lines (+{size.lines - limit})")
    else:
        lines.append("PASS")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path, help="Explicit files to check instead of tracked files.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Line cap (default: %(default)s).")
    parser.add_argument("--top", type=int, default=10, help="How many near-limit files to list (default: %(default)s).")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    paths = [path.resolve() for path in args.paths] if args.paths else tracked_python_files(root)
    sizes = measure(paths)
    print(format_report(sizes, limit=args.limit, top=args.top, root=root))
    return 1 if over_limit(sizes, args.limit) else 0


if __name__ == "__main__":
    sys.exit(main())
