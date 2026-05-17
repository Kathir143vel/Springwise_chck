"""pillar_taxonomy_component — Sustainability pillar classification component."""

from .classifier import PillarClassifier

run_pillar_classification = PillarClassifier().run

__all__ = ["PillarClassifier", "run_pillar_classification"]
