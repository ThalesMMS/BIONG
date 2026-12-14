from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

RUNNER_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "learning_discovery"
    / "2026-05-07"
    / "run_continuous_survival.py"
)


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_continuous_survival_under_test", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvaluationOnlyModeTest(unittest.TestCase):
    def test_malecns_skips_training_but_keeps_its_own_policy(self) -> None:
        runner = _load_runner()
        self.assertEqual(runner._evaluation_only_mode("malecns_connectome_policy"), (True, False))

    def test_oracle_variant_installs_the_oracle(self) -> None:
        runner = _load_runner()
        self.assertEqual(runner._evaluation_only_mode("behavior_tree_oracle_policy"), (True, True))

    def test_trainable_variants_train_without_oracle(self) -> None:
        runner = _load_runner()
        self.assertEqual(runner._evaluation_only_mode("modular_full"), (False, False))


if __name__ == "__main__":
    unittest.main()
