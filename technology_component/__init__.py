"""technology_component — Technology tagging component."""

from .tagger import TechnologyTagger

run_technology_component = TechnologyTagger().run
run_tech_tagging = run_technology_component

__all__ = ["TechnologyTagger", "run_technology_component", "run_tech_tagging"]
