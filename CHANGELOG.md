# Changelog

This changelog tracks changes that can affect benchmark reproducibility,
benchmark interpretation, or the architecture/process claims attached to
published results. It is intentionally narrower than the full commit history.

## 2026-10-27

### Benchmark Changes

- `summary.json` and trace `.jsonl` files are now strict JSON: non-finite
  floats (`NaN`, `Infinity`) are written as `null`. No existing artifact
  contained such values.
- Summary, trace and CSV outputs are written atomically (temporary file, then
  rename), so an interrupted run no longer leaves truncated files.
- Training now raises `FloatingPointError` when a training episode leaves
  non-finite network parameters, instead of finishing with a randomly acting
  brain.

### Architecture

- Checkpoint `metadata.json` gains a `weight_sha256` map; `SpiderBrain.load()`
  rejects weight files that do not match it. Checkpoints without the field
  still load. `save()` is atomic and `load()` is all-or-nothing.
- No interface, registry or architecture-signature change.

### Documentation

- `requirements.txt` declares the tested lower bounds (numpy 1.26,
  pygame-ce 2.4, defusedxml 0.7); Python 3.10 and 3.11 support, broken at
  import time before this change, is restored and verified with the full suite.

## 2026-04-23

### Benchmark Changes

- Added benchmark-package environment capture for git commit, git tag, dirty
  working-tree state, Python version, and platform in the manifest.
- Added `pip_freeze.txt` to benchmark-of-record packages so the dependency
  snapshot is preserved as a hashed package artifact.

### Documentation

- Added explicit release posture, citation guidance, and benchmark-of-record
  checklist documentation.
- Defined a lightweight release-notes convention for future benchmark or
  process changes that affect reproducibility or interpretation.

### Architecture

- No architecture or interface contract change; this entry establishes a
  release and reproducibility baseline around the existing workflow.
