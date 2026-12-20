"""Dynamic Programming module (Algorithms Encyclopedia, module 3/8).

Re-exports the public API of :mod:`dp` so both
``from dp import knapsack_01`` (inside the folder) and package-style
imports work.
"""

try:                                            # package context
    from .dp import *                           # noqa: F401,F403
    from . import dp as _dp
except ImportError:                             # plain folder context
    from dp import *                            # noqa: F401,F403
    import dp as _dp

__all__ = list(_dp.__all__)
