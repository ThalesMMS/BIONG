"""Identifiers for the experimental MaleCNS connectome policy.

This is an opt-in diagnostic brain, not an official A0 / canonical controller.
"""

from __future__ import annotations

MALECNS_CONNECTOME_POLICY_NAME: str = "malecns_connectome_policy"
MALECNS_DATASET: str = "male-cns:v1.0"
MALECNS_PORTAL: str = "https://male-cns.janelia.org/"
MALECNS_DOWNLOAD: str = "https://male-cns.janelia.org/download/"
MALECNS_NEUPRINT: str = "https://neuprint.janelia.org/"
MALECNS_GCS_PREFIX: str = "gs://flyem-male-cns/v1.0/"
MALECNS_DN_FUNCTION_CSV: str = (
    "https://raw.githubusercontent.com/flyconnectome/2025malecns/main/"
    "supplemental_data/dnan_cluster_function_20260509.csv"
)
MALECNS_CITATION: str = (
    "Berg et al., Sexual dimorphism in the complete connectome of the "
    "Drosophila male central nervous system, bioRxiv (2025), "
    "https://doi.org/10.1101/2025.10.09.680999"
)

# Default leaky-integrator step. Modeled dynamics, not recovered fly rates.
DEFAULT_LEAK: float = 0.35
DEFAULT_DYNAMICS_STEPS: int = 2
DEFAULT_READOUT_SCALE: float = 4.0
DEFAULT_STIM_SCALE: float = 1.5
