"""preprocessing — Article cleaning and preprocessing component."""

from .preprocessor import Preprocessor

run_preprocessing = Preprocessor().run

__all__ = ["Preprocessor", "run_preprocessing"]
