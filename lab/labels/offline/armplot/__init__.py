"""armplot-offline: deterministic bilingual surface-drawing instruction labels.

Public CLI entry point: ``offline/generate.py``.  The package itself uses only
the Python standard library and performs no network or model calls.
"""

from .vocab import GENERATOR_VERSION

__all__ = ["GENERATOR_VERSION"]
__version__ = GENERATOR_VERSION
