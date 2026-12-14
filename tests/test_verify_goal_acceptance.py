from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import math
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

VERIFIER_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "learning_discovery"
    / "2026-05-07"
    / "verify_goal_acceptance.py"
)


def _load_verifier() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_goal_acceptance_under_test", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verifier = _load_verifier()


def _valid_row(**overrides: object) -> dict[str, str]:
    row: dict[str, object] = {
        "runner": "continuous_survival",
        "condition": "cycle05_large_ecological_late_finetuning",
        "architecture_level": "true_monolithic_policy",
        "capacity_profile": "large",
        "reward_profile": "ecological",
        "training_regime": "late_finetuning",
        "training_episodes": "72",
        "curriculum_profile": "ecological_v2",
        "checkpoint_selection": "best",
        "checkpoint_metric": "scenario_success_rate",
        "food_smell_range": "10",
        "food_count": "4",
        "map_template": "central_burrow",
        "continuous_scenario": "continuous_survival_canonical",
        "seed": "7",
        "evaluation_reflex_scale": "0.0",
        "target_days": "10",
        "simulated_days_survived": "10.0",
        "completed_day_night_cycles": "10",
        "continuous_survival_passed": "True",
        "continuous_survival_tier": "2",
        "initial_food_distance": "4.0",
        "started_in_shelter": "True",
        "food_eaten": "3",
        "shelter_exits": "2",
        "shelter_returns": "2",
        "rest_cycle_detected": "True",
        "post_rest_cycle_verified": "True",
        "post_rest_missing_transition": "",
        "post_rest_completion_tick": "34",
        "post_rest_exit_tick": "36",
        "post_rest_feeding_tick": "46",
        "post_rest_return_tick": "49",
        "predator_contacts": "0",
        "predator_threat_exposure": "12",
        "final_health": "1.0",
        "final_hunger": "0.2",
        "final_fatigue": "0.1",
        "final_sleep_debt": "0.0",
        "deep_shelter_occupancy_rate": "0.4",
        "night_stillness_rate": "0.7",
    }
    row.update(overrides)
    return {key: str(value) for key, value in row.items()}


def _failures_for(**overrides: object) -> list[str]:
    return verifier._row_failures(_valid_row(**overrides))


def _field_failures(field: str, failures: list[str]) -> list[str]:
    return [failure for failure in failures if failure.startswith(f"{field}=")]


class NumericParsingTest(unittest.TestCase):
    def test_valid_row_has_no_failures(self) -> None:
        self.assertEqual(_failures_for(), [])

    def test_to_float_rejects_non_finite_and_malformed(self) -> None:
        for value in ("nan", "NaN", "inf", "-inf", "abc", "", None, math.nan, math.inf):
            self.assertIsNone(verifier._to_float(value), value)
        self.assertEqual(verifier._to_float("1e3"), 1000.0)
        self.assertEqual(verifier._to_float(" 0.5 "), 0.5)

    def test_to_int_requires_exact_integers(self) -> None:
        self.assertEqual(verifier._to_int("10"), 10)
        self.assertEqual(verifier._to_int("10.0"), 10)
        self.assertEqual(verifier._to_int("0"), 0)
        for value in ("10.9", "nan", "inf", "-inf", "x", ""):
            self.assertIsNone(verifier._to_int(value), value)

    def test_non_finite_metrics_fail_with_field_names(self) -> None:
        for field in ("final_health", "simulated_days_survived", "final_hunger", "predator_contacts"):
            for value in ("nan", "inf", "-inf", "not-a-number"):
                failures = _failures_for(**{field: value})
                matches = _field_failures(field, failures)
                self.assertTrue(matches, f"{field}={value} produced {failures}")
                self.assertIn("not a finite number", matches[0])

    def test_fractional_integer_fields_fail_instead_of_truncating(self) -> None:
        failures = _failures_for(target_days="10.9")
        self.assertIn("target_days='10.9' (not an integer)", failures)
        failures = _failures_for(food_eaten="2.5")
        self.assertIn("food_eaten='2.5' (not an integer)", failures)
        # Exact integer written as a float remains valid.
        self.assertEqual(_failures_for(completed_day_night_cycles="10.0"), [])

    def test_negative_counts_fail(self) -> None:
        failures = _failures_for(shelter_exits="-1")
        self.assertIn("shelter_exits='-1' (negative count)", failures)

    def test_out_of_range_normalized_metrics_fail(self) -> None:
        self.assertIn("final_health='1.5' (outside [0, 1])", _failures_for(final_health="1.5"))
        self.assertIn(
            "deep_shelter_occupancy_rate='-0.1' (outside [0, 1])",
            _failures_for(deep_shelter_occupancy_rate="-0.1"),
        )

    def test_missing_required_values_fail(self) -> None:
        for field in ("final_health", "target_days", "simulated_days_survived"):
            self.assertIn(f"{field}=<missing>", _failures_for(**{field: ""}))
        row = _valid_row()
        del row["predator_contacts"]
        self.assertIn("predator_contacts=<missing>", verifier._row_failures(row))

    def test_valid_boundary_values(self) -> None:
        self.assertEqual(_failures_for(final_health="1.0", final_hunger="0.0", final_sleep_debt="0.0"), [])
        self.assertEqual(_failures_for(food_eaten="2", shelter_exits="2", shelter_returns="1"), [])
        # Threshold boundaries still fail exactly where they did before.
        self.assertIn("final_hunger=0.95", _failures_for(final_hunger="0.95"))
        self.assertIn("final_health=0.0", _failures_for(final_health="0.0"))
        self.assertIn("deep_shelter_occupancy_rate=1.0", _failures_for(deep_shelter_occupancy_rate="1.0"))

    def test_malformed_values_never_raise(self) -> None:
        row = {key: "nan" for key in _valid_row()}
        failures = verifier._row_failures(row)
        self.assertTrue(failures)
        row = {key: "inf" for key in _valid_row()}
        self.assertTrue(verifier._row_failures(row))


class CanonicalEcologyTest(unittest.TestCase):
    def test_noncanonical_empty_and_unknown_scenarios_fail(self) -> None:
        for scenario in (
            "noncanonical_diagnostic",
            "continuous_survival_easy_v1",
            "continuous_survival_bootstrap",
            "",
            "unknown",
        ):
            failures = _failures_for(continuous_scenario=scenario)
            self.assertTrue(_field_failures("continuous_scenario", failures), scenario)
        row = _valid_row()
        del row["continuous_scenario"]
        self.assertTrue(_field_failures("continuous_scenario", verifier._row_failures(row)))

    def test_non_ecological_reward_profiles_fail(self) -> None:
        for profile in ("classic", "survival_balance", "ecological_easy_v1", ""):
            failures = _failures_for(reward_profile=profile)
            self.assertTrue(_field_failures("reward_profile", failures), profile)

    def test_canonical_ecological_row_remains_eligible(self) -> None:
        self.assertEqual(
            _failures_for(continuous_scenario="continuous_survival_canonical", reward_profile="ecological"),
            [],
        )

    def test_zero_contacts_pass_and_one_contact_fails(self) -> None:
        self.assertEqual(_field_failures("predator_contacts", _failures_for(predator_contacts="0")), [])
        failures = _failures_for(predator_contacts="1")
        self.assertIn("predator_contacts=1 (final candidate requires 0)", failures)

    def test_candidate_selection_ignores_noncanonical_passes(self) -> None:
        rows = [
            _valid_row(seed=str(seed), continuous_scenario="continuous_survival_easy_v1") for seed in range(5)
        ]
        summary = verifier._candidate_summary(rows)
        self.assertEqual(summary.pass_count, 0)
        self.assertEqual(summary.total, 5)
        self.assertTrue(_field_failures("continuous_scenario", summary.failures))


class PostRestCycleTest(unittest.TestCase):
    def test_absent_field_is_unverified_not_passing(self) -> None:
        row = _valid_row()
        for field in (
            "post_rest_cycle_verified",
            "post_rest_missing_transition",
            "post_rest_completion_tick",
            "post_rest_exit_tick",
            "post_rest_feeding_tick",
            "post_rest_return_tick",
        ):
            del row[field]
        failures = verifier._row_failures(row)
        self.assertIn("post_rest_cycle_verified=<unverified: field absent from artifact>", failures)

    def test_false_reports_missing_transition_and_ticks(self) -> None:
        failures = _failures_for(
            post_rest_cycle_verified="False",
            post_rest_missing_transition="exit",
            post_rest_completion_tick="247",
            post_rest_exit_tick="",
            post_rest_feeding_tick="",
            post_rest_return_tick="",
        )
        matches = _field_failures("post_rest_cycle_verified", failures)
        self.assertEqual(len(matches), 1)
        self.assertIn("missing_transition=exit", matches[0])
        self.assertIn("completion=247", matches[0])
        self.assertIn("exit=-", matches[0])

    def test_verified_requires_all_ticks_and_no_contradiction(self):
        for field in verifier.POST_REST_TICK_FIELDS:
            row = _valid_row()
            del row[field]
            self.assertIn(field, str(verifier._row_failures(row)))
        self.assertTrue(_failures_for(**dict.fromkeys(verifier.POST_REST_TICK_FIELDS, "")))
        self.assertTrue(_failures_for(post_rest_missing_transition="return", post_rest_return_tick=""))
        self.assertTrue(_failures_for(post_rest_missing_transition="return"))

    def test_verified_event_order(self):
        for invalid in (dict(post_rest_completion_tick="37"), dict(post_rest_feeding_tick="35"),
                        dict(post_rest_return_tick="35"), dict(post_rest_return_tick="46")):
            with self.subTest(invalid=invalid):
                self.assertTrue(_failures_for(**invalid))
        self.assertEqual(_failures_for(post_rest_completion_tick="36", post_rest_feeding_tick="36"), [])

    def test_malformed_tick_fails(self) -> None:
        failures = _failures_for(post_rest_exit_tick="3.5")
        self.assertIn("post_rest_exit_tick='3.5' (not a non-negative integer tick)", failures)


class DistinctSeedTest(unittest.TestCase):
    def test_five_distinct_passing_seeds_pass(self) -> None:
        rows = [_valid_row(seed=str(seed)) for seed in (7, 17, 29, 41, 53)]
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (5, 5))
        self.assertEqual(summary.seeds, [7, 17, 29, 41, 53])
        self.assertEqual(summary.failures, [])
        self.assertEqual(summary.notes, [])

    def test_five_copies_of_one_seed_count_once(self) -> None:
        rows = [_valid_row(seed="7") for _ in range(5)]
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (1, 1))
        self.assertEqual(summary.seeds, [7])
        self.assertIn("identical duplicate rows collapsed: 7x5", summary.notes)
        self.assertLess(summary.pass_count, verifier.REQUIRED_DISTINCT_SEEDS)

    def test_insufficient_distinct_seeds(self) -> None:
        rows = [_valid_row(seed=str(seed)) for seed in (7, 17, 29)]
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (3, 3))

    def test_conflicting_reruns_are_not_counted_and_are_reported(self) -> None:
        rows = [_valid_row(seed=str(seed)) for seed in (7, 17, 29, 41)]
        rows.append(_valid_row(seed="53"))
        rows.append(_valid_row(seed="53", shelter_exits="1"))  # a failing rerun of the same seed
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (4, 5))
        self.assertIn("conflicting reruns (not counted as passing): 53", summary.notes)
        self.assertEqual(summary.failures, ["seed 53: 2 conflicting result rows for one configuration"])

    def test_conflicting_reruns_do_not_pick_the_favourable_row(self) -> None:
        rows = [_valid_row(seed="7", shelter_exits="1"), _valid_row(seed="7")]
        summary = verifier._candidate_summary(rows)
        self.assertEqual(summary.pass_count, 0)

    def test_missing_seeds_are_ignored_and_reported(self) -> None:
        rows = [_valid_row(seed=str(seed)) for seed in (7, 17)]
        rows.append(_valid_row(seed=""))
        rows.append(_valid_row(seed="abc"))
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (2, 2))
        self.assertIn("rows without a valid seed ignored: 2", summary.notes)

    def test_seed_zero_is_a_valid_distinct_seed(self) -> None:
        rows = [_valid_row(seed=str(seed)) for seed in (0, 1, 2, 3, 4)]
        summary = verifier._candidate_summary(rows)
        self.assertEqual((summary.pass_count, summary.total), (5, 5))
        self.assertEqual(summary.seeds, [0, 1, 2, 3, 4])

    def test_best_config_prefers_more_distinct_passing_seeds(self) -> None:
        many_dupes = [_valid_row(seed="7", condition="dupes") for _ in range(10)]
        three_seeds = [_valid_row(seed=str(seed), condition="three") for seed in (7, 17, 29)]
        summary = verifier._candidate_summary(many_dupes + three_seeds)
        self.assertEqual(summary.config_key[0], "three")
        self.assertEqual(summary.pass_count, 3)

    def test_empty_input(self) -> None:
        summary = verifier._candidate_summary([])
        self.assertEqual((summary.pass_count, summary.total), (0, 0))
        self.assertIsNone(summary.config_key)


class MainEndToEndTest(unittest.TestCase):
    def _write_csv(self, path: Path, rows: list[dict[str, str]]) -> None:
        fieldnames = sorted({key for row in rows for key in row})
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def _scenario_rows(self) -> list[dict[str, str]]:
        return [
            {"architecture_level": level, "scenario": scenario, "eval_reflex_scale": "0.0"}
            for level in verifier.LADDER
            for scenario in verifier.SCENARIOS
        ]

    def _run_main(self, continuous_rows: list[dict[str, str]]) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            module = _load_verifier()
            module.OUT_DIR = out_dir
            module.CONTINUOUS_RESULTS = out_dir / "continuous_survival_results.csv"
            module.SCENARIO_MATRIX = out_dir / "scenario_matrix.csv"
            module.COMMANDS_MD = out_dir / "COMMANDS.md"
            module.REPORT_MD = out_dir / "LEARNING_CONDITIONS_REPORT.md"
            self._write_csv(module.CONTINUOUS_RESULTS, continuous_rows)
            self._write_csv(module.SCENARIO_MATRIX, self._scenario_rows())
            module.COMMANDS_MD.write_text("run_continuous_survival.py\n", encoding="utf-8")
            module.REPORT_MD.write_text("verify_goal_acceptance.py PASS\n", encoding="utf-8")
            (out_dir / "EXPERIMENT_LOG.md").write_text("log\n", encoding="utf-8")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = module.main()
            return code, buffer.getvalue()

    def test_full_ladder_with_five_distinct_seeds_passes(self) -> None:
        rows = [
            _valid_row(seed=str(seed), architecture_level=level)
            for level in verifier.LADDER
            for seed in (7, 17, 29, 41, 53)
        ]
        code, output = self._run_main(rows)
        self.assertEqual(code, 0, output)
        self.assertEqual(output.strip(), "PASS")

    def test_duplicated_seed_rows_fail_with_diagnostics(self) -> None:
        rows = [_valid_row(seed="7", architecture_level=level) for level in verifier.LADDER for _ in range(5)]
        code, output = self._run_main(rows)
        self.assertEqual(code, 1)
        self.assertIn("FAIL", output)
        self.assertIn("passed 1/1 distinct seeds", output)
        self.assertIn("identical duplicate rows collapsed: 7x5", output)

    def test_nan_row_does_not_crash_main(self) -> None:
        rows = [
            _valid_row(seed=str(seed), architecture_level=level, final_health="nan", target_days="inf")
            for level in verifier.LADDER
            for seed in (7, 17, 29, 41, 53)
        ]
        code, output = self._run_main(rows)
        self.assertEqual(code, 1)
        self.assertIn("final_health='nan' (not a finite number)", output)


if __name__ == "__main__":
    unittest.main()
