"""Directory-plugin entrypoint for Hermes Agent.

Re-exports the package from ``src/hermes_memory_xerj`` so the repository works
both as a catalog/directory plugin and as a standard pyproject.toml package.
"""

from .src.hermes_memory_xerj import XerjMemoryProvider, register

__all__ = ["XerjMemoryProvider", "register"]
