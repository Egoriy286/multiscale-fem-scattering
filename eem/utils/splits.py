"""Разбиение на train/validation/test по группам (частоты или среды)."""

from __future__ import annotations

import numpy as np

__all__ = ["group_split", "SPLIT_NAMES", "group_leakage"]

SPLIT_NAMES = ("train", "validation", "test")


def group_split(group_ids: np.ndarray, fractions=(0.67, 0.17, 0.16),
                seed: int = 2026) -> np.ndarray:
    """Разбиение по группам: 0 — train, 1 — validation, 2 — test.

    Группы перемешиваются целиком, поэтому одна частота (или одна среда) не
    попадает в разные split. ``floor(fraction·groups)`` групп уходят в
    train/validation, остаток — в test.
    """
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("Нужны три неотрицательные доли с суммой 1")
    ids = np.unique(np.asarray(group_ids))
    permutation = np.random.default_rng(int(seed)).permutation(ids)
    train, validation = np.floor(fractions[:2] * len(ids)).astype(int)
    mapping = {int(group): (0 if index < train else 1 if index < train + validation else 2)
               for index, group in enumerate(permutation)}
    return np.array([mapping[int(group)] for group in group_ids], dtype=np.int8)


def group_leakage(split: np.ndarray, group_ids: np.ndarray) -> int:
    """Максимальное число разных split у одной группы (0 — утечки нет)."""
    split = np.asarray(split)
    group_ids = np.asarray(group_ids)
    worst = 0
    for group in np.unique(group_ids):
        worst = max(worst, len(np.unique(split[group_ids == group])) - 1)
    return int(worst)
