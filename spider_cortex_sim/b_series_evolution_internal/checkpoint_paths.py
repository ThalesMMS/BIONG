from __future__ import annotations

from .constants import B_SERIES_EVOLUTION_ROOT
from .shared import (
    B0_CURRENT_BRIDGE_POLICY_NAME, B10_PROSPECTIVE_REPLAY_H48_POLICY_NAME, B11_CONFIDENCE_ARBITER_H48_POLICY_NAME,
    B12_PREDICTIVE_ATTENTION_H48_POLICY_NAME, B13_LOCAL_AFFORDANCE_SEARCH_H48_POLICY_NAME,
    B14_AFFORDANCE_UNCERTAINTY_H48_POLICY_NAME, B15_OPTION_CRITIC_H48_POLICY_NAME,
    B16_OPTION_ENSEMBLE_H48_POLICY_NAME, B17_NEUROMODULATED_ENSEMBLE_H48_POLICY_NAME,
    B18_ELIGIBILITY_TRACE_H48_POLICY_NAME, B19_EPISODIC_META_MEMORY_H48_POLICY_NAME, B1_THREAT_GUARD_POLICY_NAME,
    B20_WORKING_MEMORY_GATE_H48_POLICY_NAME, B21_HIPPOCAMPAL_REPLAY_H48_POLICY_NAME,
    B22_PROSPECTIVE_MAP_REPLAY_H48_POLICY_NAME, B23_CONFLICT_MONITOR_H48_POLICY_NAME,
    B24_PRECISION_CONFLICT_H48_POLICY_NAME, B25_METACOGNITIVE_CONFIDENCE_H48_POLICY_NAME,
    B26_ALLOSTATIC_PREDICTION_H48_POLICY_NAME, B27_AROUSAL_GAIN_H48_POLICY_NAME,
    B28_INTEROCEPTIVE_ATTENTION_H48_POLICY_NAME, B29_SALIENCE_COMPETITION_H48_POLICY_NAME,
    B2_TEMPORAL_THREAT_H48_POLICY_NAME, B30_BASAL_GANGLIA_GATE_H48_POLICY_NAME,
    B31_DOPAMINE_PREDICTION_ERROR_H48_POLICY_NAME, B32_ACTOR_CRITIC_VALUE_H48_POLICY_NAME,
    B33_TD_ERROR_DECOMPOSITION_H48_POLICY_NAME, B34_ELIGIBILITY_CREDIT_H48_POLICY_NAME,
    B35_FORWARD_MODEL_VALUE_H48_POLICY_NAME, B36_LATENT_BELIEF_STATE_H48_POLICY_NAME,
    B37_STATE_FACTOR_GATE_H48_POLICY_NAME, B38_FACTOR_ATTENTION_H48_POLICY_NAME,
    B39_ATTENTION_BINDING_H48_POLICY_NAME, B3_RECURRENT_GUARD_H48_POLICY_NAME, B40_GLOBAL_WORKSPACE_H48_POLICY_NAME,
    B41_EXECUTIVE_WORKSPACE_H48_POLICY_NAME, B42_ERROR_MONITOR_H48_POLICY_NAME,
    B43_ADAPTIVE_PRECISION_H48_POLICY_NAME, B44_THALAMIC_RELAY_H48_POLICY_NAME,
    B45_RETICULAR_INHIBITION_H48_POLICY_NAME, B46_CORTICOTHALAMIC_FEEDBACK_H48_POLICY_NAME,
    B47_OSCILLATORY_SYNCHRONY_H48_POLICY_NAME, B48_CEREBELLAR_TIMING_H48_POLICY_NAME,
    B49_STRIATAL_ACTION_GATE_H48_POLICY_NAME, B4_GENETIC_RECOVERY_H48_POLICY_NAME, B50_HABIT_CHUNKING_H48_POLICY_NAME,
    B51_DOPAMINERGIC_HABIT_MODULATION_H48_POLICY_NAME, B52_CHOLINERGIC_PRECISION_GATE_H48_POLICY_NAME,
    B53_NORADRENERGIC_AROUSAL_GAIN_H48_POLICY_NAME, B54_SEROTONERGIC_PATIENCE_GATE_H48_POLICY_NAME,
    B55_HYPOTHALAMIC_DRIVE_COUPLING_H48_POLICY_NAME, B56_HPA_STRESS_AXIS_H48_POLICY_NAME,
    B57_INSULAR_INTEROCEPTIVE_AWARENESS_H48_POLICY_NAME, B58_ACC_CONFLICT_MONITOR_H48_POLICY_NAME,
    B59_PREFRONTAL_GOAL_CONTEXT_H48_POLICY_NAME, B5_GENETIC_HOMEOSTASIS_H48_POLICY_NAME,
    B60_ORBITOFRONTAL_OUTCOME_VALUE_H48_POLICY_NAME, B61_AMYGDALA_SAFETY_VALUE_H48_POLICY_NAME,
    B62_DEFENSIVE_MODE_SELECTOR_H48_POLICY_NAME, B63_PERIAQUEDUCTAL_ESCAPE_SEQUENCE_H48_POLICY_NAME,
    B64_VAGAL_RECOVERY_BRAKE_H48_POLICY_NAME, B65_ENTERIC_ASSIMILATION_GATE_H48_POLICY_NAME,
    B66_IMMUNE_MALAISE_GATE_H48_POLICY_NAME, B67_GLIAL_ENERGY_GATE_H48_POLICY_NAME,
    B68_PROPRIOCEPTIVE_PACING_GATE_H48_POLICY_NAME, B69_VESTIBULAR_ORIENTATION_GATE_H48_POLICY_NAME,
    B6_FUSED_RISK_RECURRENT_H48_POLICY_NAME, B70_OPTIC_FLOW_STABILIZATION_GATE_H48_POLICY_NAME,
    B71_TECTAL_ORIENTING_GATE_H48_POLICY_NAME, B72_PULVINAR_ATTENTION_GATE_H48_POLICY_NAME,
    B73_RETICULAR_INHIBITION_GATE_H48_POLICY_NAME, B74_THALAMIC_REBOUND_GATE_H48_POLICY_NAME,
    B75_BASAL_THALAMIC_RELEASE_H48_POLICY_NAME, B76_CEREBELLAR_STRIDE_GATE_H48_POLICY_NAME,
    B77_OLIVARY_ERROR_CORRECTION_H48_POLICY_NAME, B7_AFFORDANCE_BUDGET_H48_POLICY_NAME,
    B8_SPATIAL_AFFORDANCE_MAP_H48_POLICY_NAME, B9_WAYPOINT_PLANNER_H48_POLICY_NAME, Path,
)

def b0_current_bridge_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B0_CURRENT_BRIDGE_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b1_threat_guard_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B1_THREAT_GUARD_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b2_temporal_threat_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B2_TEMPORAL_THREAT_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b3_recurrent_guard_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B3_RECURRENT_GUARD_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b4_genetic_recovery_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B4_GENETIC_RECOVERY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b5_genetic_homeostasis_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B5_GENETIC_HOMEOSTASIS_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b6_fused_risk_recurrent_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B6_FUSED_RISK_RECURRENT_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b7_affordance_budget_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B7_AFFORDANCE_BUDGET_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b8_spatial_affordance_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B8_SPATIAL_AFFORDANCE_MAP_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b9_waypoint_planner_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B9_WAYPOINT_PLANNER_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b10_prospective_replay_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B10_PROSPECTIVE_REPLAY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b11_confidence_arbiter_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B11_CONFIDENCE_ARBITER_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b12_predictive_attention_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B12_PREDICTIVE_ATTENTION_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b13_local_affordance_search_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B13_LOCAL_AFFORDANCE_SEARCH_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b14_affordance_uncertainty_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B14_AFFORDANCE_UNCERTAINTY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b15_option_critic_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B15_OPTION_CRITIC_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b16_option_ensemble_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B16_OPTION_ENSEMBLE_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b17_neuromodulated_ensemble_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B17_NEUROMODULATED_ENSEMBLE_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b18_eligibility_trace_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B18_ELIGIBILITY_TRACE_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b19_episodic_meta_memory_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B19_EPISODIC_META_MEMORY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b20_working_memory_gate_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B20_WORKING_MEMORY_GATE_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b21_hippocampal_replay_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B21_HIPPOCAMPAL_REPLAY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b22_prospective_replay_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B22_PROSPECTIVE_MAP_REPLAY_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b23_conflict_monitor_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B23_CONFLICT_MONITOR_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b24_precision_conflict_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B24_PRECISION_CONFLICT_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b25_metacognitive_confidence_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B25_METACOGNITIVE_CONFIDENCE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b26_allostatic_prediction_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B26_ALLOSTATIC_PREDICTION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b27_arousal_gain_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return root_path / B27_AROUSAL_GAIN_H48_POLICY_NAME / f"seed_{int(seed)}" / "best"


def b28_interoceptive_attention_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B28_INTEROCEPTIVE_ATTENTION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b29_salience_competition_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B29_SALIENCE_COMPETITION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b30_basal_ganglia_gate_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B30_BASAL_GANGLIA_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b31_dopamine_prediction_error_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B31_DOPAMINE_PREDICTION_ERROR_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b32_actor_critic_value_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B32_ACTOR_CRITIC_VALUE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b33_td_error_decomposition_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B33_TD_ERROR_DECOMPOSITION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b34_eligibility_credit_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B34_ELIGIBILITY_CREDIT_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b35_forward_model_value_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B35_FORWARD_MODEL_VALUE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b36_latent_belief_state_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B36_LATENT_BELIEF_STATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b37_state_factor_gate_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B37_STATE_FACTOR_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b38_factor_attention_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B38_FACTOR_ATTENTION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b39_attention_binding_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B39_ATTENTION_BINDING_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b40_global_workspace_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B40_GLOBAL_WORKSPACE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b41_executive_workspace_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B41_EXECUTIVE_WORKSPACE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b42_error_monitor_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B42_ERROR_MONITOR_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b43_adaptive_precision_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B43_ADAPTIVE_PRECISION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b44_thalamic_relay_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B44_THALAMIC_RELAY_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b45_reticular_inhibition_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B45_RETICULAR_INHIBITION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b46_corticothalamic_feedback_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B46_CORTICOTHALAMIC_FEEDBACK_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b47_oscillatory_synchrony_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B47_OSCILLATORY_SYNCHRONY_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b48_cerebellar_timing_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B48_CEREBELLAR_TIMING_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b49_striatal_action_gate_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B49_STRIATAL_ACTION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b50_habit_chunking_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B50_HABIT_CHUNKING_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b51_dopaminergic_habit_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B51_DOPAMINERGIC_HABIT_MODULATION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b52_cholinergic_precision_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B52_CHOLINERGIC_PRECISION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b53_noradrenergic_arousal_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B53_NORADRENERGIC_AROUSAL_GAIN_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b54_serotonergic_patience_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B54_SEROTONERGIC_PATIENCE_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b55_hypothalamic_drive_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B55_HYPOTHALAMIC_DRIVE_COUPLING_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b56_hpa_stress_axis_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B56_HPA_STRESS_AXIS_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b57_insular_interoceptive_awareness_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B57_INSULAR_INTEROCEPTIVE_AWARENESS_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b58_acc_conflict_monitor_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B58_ACC_CONFLICT_MONITOR_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b59_prefrontal_goal_context_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B59_PREFRONTAL_GOAL_CONTEXT_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b60_orbitofrontal_outcome_value_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B60_ORBITOFRONTAL_OUTCOME_VALUE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b61_amygdala_safety_value_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B61_AMYGDALA_SAFETY_VALUE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b62_defensive_mode_selector_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B62_DEFENSIVE_MODE_SELECTOR_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b63_periaqueductal_escape_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B63_PERIAQUEDUCTAL_ESCAPE_SEQUENCE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b64_vagal_recovery_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B64_VAGAL_RECOVERY_BRAKE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b65_enteric_assimilation_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B65_ENTERIC_ASSIMILATION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b66_immune_malaise_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B66_IMMUNE_MALAISE_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b67_glial_energy_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B67_GLIAL_ENERGY_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b68_motor_pacing_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B68_PROPRIOCEPTIVE_PACING_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b69_vestibular_orientation_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B69_VESTIBULAR_ORIENTATION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b70_optic_flow_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B70_OPTIC_FLOW_STABILIZATION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b71_tectal_orienting_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B71_TECTAL_ORIENTING_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b72_pulvinar_attention_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B72_PULVINAR_ATTENTION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b73_reticular_inhibition_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B73_RETICULAR_INHIBITION_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b74_thalamic_rebound_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B74_THALAMIC_REBOUND_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b75_basal_thalamic_release_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B75_BASAL_THALAMIC_RELEASE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b76_cerebellar_stride_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B76_CEREBELLAR_STRIDE_GATE_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )


def b77_olivary_error_checkpoint_path(
    *,
    root: str | Path = B_SERIES_EVOLUTION_ROOT,
    seed: int = 7,
) -> Path:
    root_path = Path(root)
    return (
        root_path
        / B77_OLIVARY_ERROR_CORRECTION_H48_POLICY_NAME
        / f"seed_{int(seed)}"
        / "best"
    )
