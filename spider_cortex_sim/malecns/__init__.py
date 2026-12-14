"""Experimental MaleCNS connectome brain adapter.

Not an official A0 controller and not a claim of recovered fly physiology.
"""

from .constants import MALECNS_CONNECTOME_POLICY_NAME, MALECNS_DATASET
from .mapping import READOUT_MAPPINGS, SENSORY_MAPPINGS, mapping_table_records
from .policy import MaleCNSConnectomePolicy

__all__ = [
    "MALECNS_CONNECTOME_POLICY_NAME",
    "MALECNS_DATASET",
    "MaleCNSConnectomePolicy",
    "READOUT_MAPPINGS",
    "SENSORY_MAPPINGS",
    "mapping_table_records",
]
