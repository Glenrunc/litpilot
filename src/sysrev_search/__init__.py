"""Reproducible, exhaustive search phase for systematic reviews.

Query building, multi-source search, dedup, citation chasing, PRISMA-S log.
"""

from importlib.metadata import version

# Single source of truth: the version in pyproject.toml (bump with `uv version --bump`).
__version__ = version("sysrev-search")
