"""quality_check_component — Dual-gate quality-check stage.

Pipeline position::

    innovation_filter → quality_check → pillar + technology

Only articles that are ``qc_is_winner == True`` after this stage are
forwarded to the pillar taxonomy and technology tagging components.
"""

from .checker import QualityChecker

run_quality_check = QualityChecker().run

__all__ = [
    "QualityChecker",
    "run_quality_check",
]
