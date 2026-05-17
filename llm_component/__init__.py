"""llm_component — Top-level package for all LLM-related components.

Sub-packages
------------
prompt_templates
    YAML prompt files for each stage + ``load_prompt()`` loader utility.
schemas
    Pydantic models for structured LLM outputs across all four stages.

Quick reference
---------------
    Stage                     | Prompt YAML                     | Schema(s)
    --------------------------|---------------------------------|----------------------
    innovation_classifier     | innovation_classifier.yaml      | InnovationVerdict
    pillar_taxonomy_component | pillar_taxonomy_component.yaml  | ClassificationResponse
    technology_component      | technology_component.yaml       | TechTagResponse
    quality_check_component   | quality_check_component.yaml    | QCValidation
"""
