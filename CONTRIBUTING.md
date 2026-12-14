# Contributing

This is an experimental research codebase. Keep contributions small,
reviewable, and tied to simulator behavior, benchmark reproducibility, or
documentation clarity.

## Local Setup

Use [README.md](README.md) as the source of truth for:

- Python 3.10+ (minimum) and the pinned developer interpreter in
  `.python-version`
- choosing `PYTHON_BIN`
- creating a virtual environment
- installing dependencies (`requirements-dev.txt` for tests and lint)
- running the smoke workflow

Run commands from the repository root.

### Tested Dependency Range

The lower bounds in `requirements.txt` are the oldest versions the full suite
was run against. Verified on 2026-10-27 with `pytest tests -n 4` (6,563 passed,
4 skipped, no failures in each environment):

| Python | numpy | pygame-ce | defusedxml |
| --- | --- | --- | --- |
| 3.10.20 | 1.26.4 | 2.4.1 | 0.7.1 |
| 3.11.17 | 1.26.4 | 2.4.1 | 0.7.1 |
| 3.12.3 | 2.5.4 | 2.5.8 | 0.7.1 |

Raise a lower bound when a change needs a newer API, and re-run the suite on
the oldest supported Python (3.10) before relying on features added in 3.11+,
such as `BaseException.add_note` or hashable `types.MappingProxyType`
dataclass defaults.

## Local Validation

CI is out of scope (see `AGENTS.md`). Before committing, run the local gate:

```bash
$PYTHON_BIN check.py          # ruff, source-size cap, fast tests (-m "not slow" -n 4)
$PYTHON_BIN check.py --full   # same, with the whole test suite
```

It stops at the first failing step and exits non-zero. The individual steps
are described in [Linting](#linting), [Running Tests](#running-tests) and
[Source Size Cap](#source-size-cap). Offline-analysis report bundles are
checked separately with `$PYTHON_BIN verify_index_portability.py <report_dir>`.

## Linting

`ruff` is configured in `pyproject.toml` with a deliberately small rule set
(syntax errors and pyflakes checks that catch runtime failures). Run it before
opening a pull request:

```bash
$PYTHON_BIN -m ruff check .
```

Rules are adopted incrementally. Do not enable formatting or import-style rules
together with unrelated repository-wide reformatting.

`from module import *` is rejected (F403/F405) because it hides misspelled or
removed names from the undefined-name checks until that code path runs. Files
that predate the rule are listed in `[tool.ruff.lint.per-file-ignores]`; the
list may only shrink. When you edit one of them, replace its star import with
explicit imports (compatibility facades keep re-exporting through an explicit
`__all__`) and delete its line from the list.

## Running Tests

Run the full test suite before opening a pull request:

```bash
$PYTHON_BIN -m unittest discover -s tests -v
```

For documentation-only changes, say whether tests were skipped.

### Optional pytest runner

`pytest` (from `requirements-dev.txt`) is supported as a local runner without
rewriting any `TestCase`. It collects the same tests as unittest discovery: the
B-series and ablation case partitions do not match `test_*.py`, so they are
collected once, through their facades (`tests/test_b_series.py`, ...). Verified
on 2026-09-05: unittest discovered 6,523 test IDs and pytest 6,523; the sets are
identical when compared on `Class.method` (module names differ only because
unittest reports the defining partition and pytest reports the facade).

Measured on the reference machine (i7-14700K, 28 logical CPUs, 128 GB, Windows
11, Python 3.12.0, numpy 2.3.5 with OpenBLAS `MAX_THREADS=24`):

| Command | Tests | Wall time |
| --- | --- | --- |
| `python -m unittest discover -s tests` | 6,5xx | 704 s |
| `python -m pytest tests` | 6,5xx | 708 s |
| `python -m pytest tests -n 4` | 6,5xx | 220 s, 221 s (two runs) |
| `python -m pytest tests -n 8` | 6,5xx | 243 s |
| `python -m pytest tests -m "not slow"` | 6,398 | 230 s |
| `python -m pytest tests -m "not slow" -n 4` | 6,398 | 98 s |

Recommendations that follow from those numbers:

- Use `-n 4`. Eight workers were slower than four (per-worker import cost plus
  OpenBLAS thread pools competing for cores), so `-n auto` (28 workers here) is
  not recommended. If you experiment with more workers, set
  `OPENBLAS_NUM_THREADS=1` first and re-measure.
- All test writes go to `tempfile` directories; the only repository files read
  by tests are the tracked `tests/fixtures/spider_summary.json`,
  `tests/fixtures/spider_trace.jsonl` and `spider_brain/` fixtures, read-only. Three `-n 4`/`-n 8` runs passed with no
  collisions. A test that writes to a shared path must be fixed before it is
  run under workers.
- The `slow` marker is applied in `tests/conftest.py` from an explicit list of
  140 test IDs whose measured serial time was at least 2.0 s (they account for
  about two thirds of the summed test time; 93 of them are B-series checkpoint
  and runtime cases). `-m "not slow"` is therefore a concrete measured fast
  subset, not an estimate. The `benchmark` marker groups benchmark-package and
  gate-artifact tests by purpose, independent of duration.
- Regenerate the slow list when the suite changes:

  ```bash
  $PYTHON_BIN -m pytest tests -q -n 4 --durations=0 > durations.log
  ```

  then keep every `<module>::<Class>::<test>` whose summed `setup`/`call`/
  `teardown` time is at least `SLOW_THRESHOLD_SECONDS` and paste the list into
  `SLOW_TEST_IDS`.

unittest remains the documented runner of record; pytest and `pytest-xdist` are
conveniences.

## Source Size Cap

Every tracked `.py` file must stay at or below 2,000 lines (see `AGENTS.md`).
Check the tracked tree and see which files have the least room left:

```bash
$PYTHON_BIN check_source_size.py
```

The command reads the file list from `git ls-files`, so virtual environments,
caches and untracked scratch files never influence it. It exits non-zero and
names the offending path and line count when any file exceeds the cap.

Do not split a module mechanically because it is close to the cap. Extract a
cohesive responsibility only when a concrete addition needs the room or an
ownership problem is demonstrated, keep the public import path working through
the existing facade, and compare the discovered test IDs before and after:

```bash
$PYTHON_BIN -m pytest --collect-only -q tests > /tmp/ids_before.txt
# ... move the tests ...
$PYTHON_BIN -m pytest --collect-only -q tests > /tmp/ids_after.txt
diff /tmp/ids_before.txt /tmp/ids_after.txt
```

Checkpoint fixtures and behaviour must be preserved by any such move.

### Near-limit test modules and where new tests belong

The B-series suites are partitioned by responsibility and re-exported through
`tests/test_b_series.py`, which is the discovery facade `unittest` sees. Add
new cases to the partition that owns the responsibility rather than to whichever
file has room:

| Module | Owns | Add new tests to |
| --- | --- | --- |
| `tests/b_series_cases/bseriesevolutiongatetest_helpers.py` | `BSeriesEvolutionGateTestHelpers` mixin: synthetic result builders `_b4_result` through `_b73_corridor_result` shared by the gate partitions | Nothing. From B74 on, per-level result builders live in the gate partition that uses them (`bseriesevolutiongatetest_part5.py` holds `_b74_corridor_result` .. `_b78_corridor_result`). Continue that pattern for B79+. |
| `tests/b_series_cases/bseriescheckpointtest_part2.py` | checkpoint transfer/coverage reporting across B1-B77 | `bseriescheckpointtest_part5.py` (B73-B78) or `bseriescheckpointtest_part6.py` (currently B78 only) for new levels; cross-level transfer contracts stay in the part that already owns the source level |
| `tests/b_series_cases/bseriescheckpointtest_part4.py` | checkpoint trace-field and primitive contracts for B37-B72 | `bseriescheckpointtest_part5.py` / `part6.py` for B73+ |
| `tests/b_series_cases/bseriesactionspacetest.py` | B-series action-space, frozen-policy and gradient-norm contracts | `bseriesactionspacetest_part2.py` (currently one case), which exists for exactly this growth |

Shared fixtures (`_save_bNN_*_source`, policy names, effective levels) live in
`tests/b_series_cases/shared.py`; new levels add their fixture there, not in a
test partition.

## Proposing Changes

- Open an issue first for large behavior, architecture, or benchmark changes.
- Keep pull requests focused on one concern.
- Describe the research or reproducibility motivation, not only the code change.
- Do not assume public API stability. This repository prioritizes benchmark
  rigor and explicit interface metadata over long-term compatibility.
- Update docs and tests when behavior, CLI output, benchmark artifacts, or
  interfaces change.

## Interface Governance

The pull-request template is the checklist of record for interface-sensitive
changes. Review whether your change affects the interface registry, generated
interface docs, architecture signature, checkpoint compatibility, `summary`, or
`behavior_csv` outputs.

For interface or public-contract changes, confirm:

- [ ] interface versions are updated or intentionally unchanged
- [ ] `architecture_signature()` and the interface registry fingerprint are
      reviewed
- [ ] `docs/interfaces.md` is regenerated and checked
- [ ] save/load compatibility and checkpoint rejection behavior are verified
      when applicable
- [ ] tests cover schema, save/load, `summary`, and `behavior_csv` behavior when
      public contracts change

Explain what changed, why it changed, and how it was checked. Link related
issues when available.

Maintainer response is best-effort. No review or support timeline is guaranteed.
