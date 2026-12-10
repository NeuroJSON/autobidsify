# =============================================================================
# AutoBIDSify - Automated BIDS Standardization with an LLM-First Framework
#
# Authors:   Yiyi Liu <liu.yiyi3 at northeastern.edu>
#            Qianqian Fang <q.fang at neu.edu>
# Copyright: Yiyi Liu, Qianqian Fang, 2025-2026
# License:   MIT, see LICENSE for details
# Website:   https://neurojson.org/Page/autobidsify
#
# Reference:
#   Y. Liu and Q. Fang, "Auto-BIDSify: An LLM-First Automated Neuroimaging Data
#   Standardization Framework," Optica Biophotonics Congress 2026, paper BW2A.1.
#   https://doi.org/10.1364/BRAIN.2026.BW2A.1
# =============================================================================
"""BIDS Pipeline Stages"""

from autobidsify.stages.ingest import ingest_data
from autobidsify.stages.evidence import build_evidence_bundle
from autobidsify.stages.classification import classify_files
from autobidsify.stages.trio import (
    trio_generate_all,
    generate_dataset_description,
    generate_readme,
    generate_participants,
)

__all__ = [
    "ingest_data",
    "build_evidence_bundle",
    "classify_files",
    "trio_generate_all",
    "generate_dataset_description",
    "generate_readme",
    "generate_participants",
]