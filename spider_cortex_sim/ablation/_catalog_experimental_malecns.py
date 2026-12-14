from __future__ import annotations

from typing import Dict

from ._catalog_shared import (
    DirectPolicyDiagnosticVariantSpec,
    build_direct_policy_diagnostic_configs,
    direct_policy_diagnostic_variant,
)
from ._config_model import BrainAblationConfig


EXPERIMENTAL_MALECNS_VARIANT_SPECS: tuple[DirectPolicyDiagnosticVariantSpec, ...] = (
    direct_policy_diagnostic_variant(
        "malecns_connectome_policy",
        enable_food_direction_bias=False,
    ),
)


def experimental_malecns_configs(profile_fields: dict[str, object]) -> Dict[str, BrainAblationConfig]:
    """Opt-in experimental connectome policy. Not a canonical ablation default."""
    return build_direct_policy_diagnostic_configs(
        EXPERIMENTAL_MALECNS_VARIANT_SPECS,
        profile_fields,
    )
