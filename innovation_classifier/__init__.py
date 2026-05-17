"""innovation_classifier — Innovation classification component."""

from .classifier import InnovationClassifier

run_innovation_classifier = InnovationClassifier().run
run_innovation_filter = run_innovation_classifier

__all__ = [
    "InnovationClassifier",
    "run_innovation_classifier",
    "run_innovation_filter",
]
