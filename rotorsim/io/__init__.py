"""
rotorsim.io — Input/output: configuration loading.

Modules
-------
config : RotorConfig dataclass + YAML loader.
"""

from rotorsim.io.config import RotorConfig, InertiaConfig, load_config

__all__ = [
    "RotorConfig",
    "InertiaConfig",
    "load_config",
]
