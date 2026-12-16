"""Пакет ``eem.gmsfem``: многомасштабная редукция (GMsFEM) поверх eem.fem."""

from __future__ import annotations

from .multiscale import (
    CoarseSpace, MultiscaleSolver, build_coarse_space, coarse_p1_prolongation,
    partition_of_unity, solve_reduced,
)

__all__ = [
    "CoarseSpace", "MultiscaleSolver", "build_coarse_space", "coarse_p1_prolongation",
    "partition_of_unity", "solve_reduced",
]
