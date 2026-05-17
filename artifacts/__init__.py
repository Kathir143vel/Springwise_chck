"""artifacts — Taxonomy loading utilities for the Springwise pipeline."""

from .loader import TaxonomyLoader

load_taxonomy = TaxonomyLoader.load_taxonomy
load_pillar_taxonomy = TaxonomyLoader.load_pillar_taxonomy
get_permitted_names = TaxonomyLoader.get_permitted_names
serialise_taxonomy = TaxonomyLoader.serialise_taxonomy

__all__ = [
    "TaxonomyLoader",
    "load_taxonomy",
    "load_pillar_taxonomy",
    "get_permitted_names",
    "serialise_taxonomy",
]
