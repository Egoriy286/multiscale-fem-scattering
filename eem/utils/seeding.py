"""Детерминизм: единая точка установки seed для numpy и torch."""

from __future__ import annotations

import os
import random

import numpy as np

__all__ = ["set_seed", "default_generator", "RNG"]


class RNG:
    """Воспроизводимый генератор ``numpy`` c явным seed."""

    def __init__(self, seed: int = 2026):
        self.seed = int(seed)
        self.generator = np.random.default_rng(self.seed)

    def reset(self, seed: int | None = None) -> "RNG":
        if seed is not None:
            self.seed = int(seed)
        self.generator = np.random.default_rng(self.seed)
        return self

    def permutation(self, size: int) -> np.ndarray:
        return self.generator.permutation(size)

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        return float(self.generator.uniform(low, high))


def set_seed(seed: int = 2026, *, deterministic: bool = True) -> int:
    """Выставить seed для ``random``, ``numpy`` и (если есть) ``torch``.

    Возвращает использованный seed, чтобы его можно было записать в отчёт.
    """
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # pragma: no cover - окружение без torch
        return seed
    torch.manual_seed(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - старый torch
            pass
    return seed


def default_generator(seed: int = 2026) -> np.random.Generator:
    return np.random.default_rng(int(seed))
