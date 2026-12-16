"""Совместимость: модуль переехал в :mod:`eem.gmsfem.multiscale`.

Старые импорты ``eem.fem.multiscale`` сохранены через реэкспорт публичного API.
"""

from __future__ import annotations

from ..gmsfem.multiscale import (
    CoarseSpace, MultiscaleSolver, build_coarse_space, coarse_p1_prolongation,
    partition_of_unity, solve_reduced,
)

__all__ = [
    "CoarseSpace", "MultiscaleSolver", "build_coarse_space", "coarse_p1_prolongation",
    "partition_of_unity", "solve_reduced",
]
