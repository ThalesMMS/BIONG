"""pytest-only collection hooks for the optional local pytest runner.

unittest discovery ignores this file. It adds two markers registered in
``pyproject.toml``:

- ``benchmark``: tests whose *purpose* is benchmark-package / benchmark-of-record
  assembly, grouped by module path regardless of how long they take;
- ``slow``: tests whose *measured* serial wall time exceeds
  ``SLOW_THRESHOLD_SECONDS`` on the reference machine, listed explicitly in
  ``SLOW_TEST_IDS`` (module + class + test name) so the fast subset is a concrete,
  reproducible selection rather than a promise.

Usage (see CONTRIBUTING.md "Running Tests"):

    python -m pytest -m "not slow"          # measured fast subset
    python -m pytest -m "not slow and not benchmark"
    python -m pytest -n 4                   # bounded parallel full run
"""

from __future__ import annotations

from pathlib import Path

import pytest

SLOW_THRESHOLD_SECONDS = 2.0

# Module path prefixes (relative to the repository root, POSIX separators) whose
# tests exercise benchmark-package assembly or benchmark-of-record evidence.
BENCHMARK_MODULE_PREFIXES: tuple[str, ...] = (
    "tests/test_benchmark_package",
    "tests/test_generate_gate_artifacts.py",
    "tests/test_gate_reports.py",
)

# ``<module basename>::<Class>::<test>`` entries measured above the threshold with
# ``python -m pytest --durations=0`` on 2026-09-05 (Python 3.12, serial run).
# Regenerate with tools described in CONTRIBUTING.md when the suite changes.
SLOW_TEST_IDS: frozenset[str] = frozenset(
    {
        "test_ablations_behavior.py::CorticalModuleBankRecurrentModulesTestPart5::test_collect_direct_policy_probe_trace_distillation_rollout_collects_trace_samples",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b49_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b50_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b51_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b52_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b53_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b54_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b55_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b56_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b57_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b58_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b59_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b60_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b61_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b62_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b63_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b64_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b65_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b66_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b67_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b68_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b69_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b70_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b71_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b72_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b73_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b74_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b75_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b76_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart2::test_b77_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b49_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b50_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b51_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b52_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b53_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b54_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b55_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b56_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b57_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b58_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b59_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b60_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b61_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b62_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b63_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b64_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b65_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b66_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b67_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b68_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b69_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b70_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b71_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart4::test_b72_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b73_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b74_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b75_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b76_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b77_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart5::test_b78_trace_fields_and_primitive_contract",
        "test_b_series.py::BSeriesCheckpointTestPart6::test_b78_transfer_reports_source_parent_and_coverage",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b41_executive_workspace_uses_b40_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b46_corticothalamic_feedback_uses_b45_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b48_cerebellar_timing_uses_b47_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b49_striatal_action_gate_uses_b48_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b50_habit_chunking_uses_b49_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b51_dopaminergic_habit_uses_b50_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b52_cholinergic_precision_uses_b51_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b53_noradrenergic_arousal_uses_b52_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b54_serotonergic_patience_uses_b53_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b55_hypothalamic_drive_uses_b54_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b56_hpa_stress_axis_uses_b55_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b57_insular_interoception_uses_b56_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b58_acc_conflict_monitor_uses_b57_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b59_prefrontal_goal_context_uses_b58_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b60_orbitofrontal_value_uses_b59_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart2::test_b61_amygdala_safety_uses_b60_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b62_defensive_mode_uses_b61_transfer",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b63_periaqueductal_escape_sequences_b62_defense",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b64_vagal_recovery_brake_uses_b63_escape_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b65_enteric_assimilation_uses_b64_recovery_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b66_immune_malaise_uses_b65_assimilation_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b67_glial_energy_uses_b66_immune_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b68_motor_pacing_uses_b67_glial_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b69_vestibular_orientation_uses_b68_motor_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b70_optic_flow_uses_b69_orientation_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b71_tectal_orienting_uses_b70_optic_flow_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b72_pulvinar_attention_filters_b71_orienting_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b73_reticular_inhibition_uses_b72_attention_filter",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b74_thalamic_rebound_releases_b73_inhibition_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b75_basal_thalamic_release_times_b74_rebound_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b76_cerebellar_stride_gate_smooths_b75_release_context",
        "test_b_series.py::BSeriesRuntimeTestPart3::test_b77_olivary_error_correction_uses_b76_stride_context",
        "test_b_series.py::BSeriesRuntimeTestPart4::test_b78_vestibular_balance_uses_b77_error_context",
        "test_capacity_sweeps.py::OfflineCapacitySweepsTest::test_build_capacity_sweep_tables_includes_guidance_and_matrix",
        "test_capacity_sweeps.py::OfflineCapacitySweepsTest::test_build_report_data_uses_capacity_sweep_parameter_counts_as_fallback",
        "test_capacity_sweeps.py::OfflineCapacitySweepsTest::test_extract_capacity_sweeps_builds_rows_and_interpretations",
        "test_capacity_sweeps.py::OfflineCapacitySweepsTest::test_write_report_emits_capacity_comparison_svg_when_data_exists",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_ablation_suite_uses_budget_profile_defaults",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_learning_evidence_freeze_half_budget_records_freeze_point",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_learning_evidence_reports_conditions_deltas_and_rows",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_noise_robustness_returns_matrix_and_rows",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_focus_scenarios_subset_of_names",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_focus_summary_has_both_regimes",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_returns_deltas_vs_flat_key",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_scenario_names_recorded_in_payload",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_seeds_recorded_in_payload",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_v1_reports_focus_scenarios_and_rows",
        "test_comparison.py::ComparisonWorkflowTest::test_compare_training_regimes_v2_reports_check_specs_and_rows",
        "test_comparison.py::ComparisonWorkflowTest::test_comparison_workflow_reports_profiles_and_maps",
        "test_comparison.py::ComparisonWorkflowTest::test_training_guardrail_matrix_stays_finite_and_minimally_viable",
        "test_comparison_capacity_sweeps.py::CompareCapacitySweepsTest::test_capacity_sweep_returns_all_profiles_and_architectures",
        "test_comparison_capacity_sweeps.py::CompareCapacitySweepsTest::test_plural_name_remains_compatible_alias",
        "test_comparison_learning_evidence.py::LearningEvidenceComparisonHelpersTest::test_compare_learning_evidence_conditions_have_required_fields",
        "test_comparison_learning_evidence.py::LearningEvidenceComparisonHelpersTest::test_compare_learning_evidence_evidence_summary_has_gate_fields",
        "test_comparison_learning_evidence.py::LearningEvidenceComparisonHelpersTest::test_compare_learning_evidence_rows_contain_all_learning_evidence_columns",
        "test_report.py::CombinedLadderReportTest::test_build_combined_ladder_report_merges_local_tasks_and_distillation",
        "test_report.py::OfflineAnalysisArtifactStateTest::test_capacity_sweep_report_uses_fallback_note_when_only_interpretations_exist",
        "test_robustness.py::NoiseRobustnessWorkflowTest::test_compare_noise_robustness_payload_contains_required_keys",
        "test_training.py::SpiderTrainingCoreTest::test_classic_training_keeps_metrics_and_minimal_foraging",
        "test_training.py::SpiderTrainingCoreTest::test_non_default_map_stays_runnable",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_ablation_variant_emits_summary_and_csv_columns",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_curriculum_emits_summary_comparison_and_csv_columns",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_does_not_synthesize_checkpointing_without_selection_run",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_learning_evidence_emits_summary_and_csv_columns",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_noise_robustness_emits_summary_and_csv_columns",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_noise_robustness_rejects_incompatible_workflow_flags",
        "test_training_cli.py::SpiderTrainingCliTest::test_cli_noise_robustness_short_summary_reports_score_and_dimensions",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_execute_training_schedule_curriculum_sets_regime_mode_curriculum",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_csv_rows_contain_regime_columns",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_is_reproducible_for_same_seed",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_phase_budgets_sum_equals_episodes",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_phase_status_is_valid_value",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_phases_have_required_fields",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_records_training_regime_and_phase_summary",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_summary_has_four_phases",
        "test_training_curriculum.py::SpiderTrainingCurriculumTest::test_train_curriculum_total_episodes_recorded_correctly",
        "test_training_regimes.py::TrainingRegimeCliTest::test_curriculum_comparison_cli_threads_checkpoint_selection_config",
        "test_training_regimes.py::TrainingRegimeCliTest::test_learning_evidence_cli_passes_distillation_teacher_checkpoint",
        "test_training_regimes.py::TrainingRegimeSimulationTest::test_named_regime_comparison_reports_competence_gaps",
    }
)


def _relative_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    root = Path(str(config.rootpath)).resolve()
    for item in items:
        module_path = _relative_posix(Path(str(item.fspath)), root)
        if module_path.startswith(BENCHMARK_MODULE_PREFIXES):
            item.add_marker(pytest.mark.benchmark)
        short_id = f"{Path(module_path).name}::{item.nodeid.split('::', 1)[1]}" if "::" in item.nodeid else item.nodeid
        if short_id in SLOW_TEST_IDS:
            item.add_marker(pytest.mark.slow)
