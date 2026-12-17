"""SubMax-CP: per-sub-type conformal guarantees for family-level intrusion-detection triage."""
from .core import (
    FamilyMondrianCP,
    SubMaxCP,
    aps_scores,
    conformal_quantile,
    coverage_report,
    lac_scores,
    n_min,
)

__version__ = "1.0.0"
__all__ = [
    "SubMaxCP",
    "FamilyMondrianCP",
    "coverage_report",
    "conformal_quantile",
    "n_min",
    "lac_scores",
    "aps_scores",
]
