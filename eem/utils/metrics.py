"""Метрики в согласованной P1-норме (единственная реализация в пакете).

Все ошибки пакета — относительная комплексная L2-норма с той же матрицей масс
``M``, что и в нейрооператорных экспериментах:

    e(a, b) = sqrt((a-b)* M (a-b)) / sqrt(b* M b).

Модуль не зависит от ``torch``: обучение пересчитывает ту же величину в
пространстве POD-коэффициентов (см. :mod:`eem.models`), где она совпадает с
этой по построению базиса.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

__all__ = ["mass_norm2", "mass_norms", "relative_l2", "relative_l2_batched"]


def mass_norm2(mass: sparse.spmatrix | None, fields: np.ndarray, *,
               block: int = 128) -> np.ndarray:
    """Квадраты норм ``x* M x`` для полей ``(n, nodes)`` или ``(nodes,)``.

    ``mass=None`` означает обычное евклидово скалярное произведение (например
    для POD коэффициентов среды, где матрица масс не нужна).
    """
    fields = np.asarray(fields)
    single = fields.ndim == 1
    values = fields.reshape(-1, fields.shape[-1])
    result = np.empty(len(values))
    for start in range(0, len(values), block):
        chunk = values[start:start + block]
        weighted = chunk if mass is None else (mass @ chunk.T).T
        result[start:start + block] = np.real(np.sum(chunk.conj() * weighted, axis=1))
    return result[0] if single else result


def mass_norms(mass: sparse.spmatrix | None, fields: np.ndarray, **kwargs) -> np.ndarray:
    """Нормы (не квадраты) ``sqrt(x* M x)``."""
    return np.sqrt(np.maximum(mass_norm2(mass, fields, **kwargs), 0.0))


def relative_l2(mass: sparse.spmatrix | None, true: np.ndarray,
                pred: np.ndarray) -> np.ndarray:
    """Относительная L2-ошибка; форма ``(..., ndofs)``, нулевая ссылка → 0 или inf."""
    true, pred = np.broadcast_arrays(np.asarray(true), np.asarray(pred))
    shape = true.shape[:-1]
    reference = true.reshape(-1, true.shape[-1])
    approximation = pred.reshape(-1, pred.shape[-1])
    denominator = mass_norm2(mass, reference)
    numerator = mass_norm2(mass, approximation - reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.sqrt(np.divide(numerator, denominator,
                                   out=np.full(len(reference), np.inf), where=denominator > 0))
    return np.where((denominator == 0) & (numerator == 0), 0.0, result).reshape(shape)


def relative_l2_batched(mass: sparse.spmatrix | None, true, pred, *,
                        block: int = 64) -> np.ndarray:
    """То же для длинных массивов (memmap), чтобы ограничить память."""
    true, pred = np.asarray(true), np.asarray(pred)
    if true.shape != pred.shape:
        raise ValueError("Эталон и приближение должны совпадать по форме")
    result = np.empty(len(true))
    for start in range(0, len(true), block):
        stop = min(start + block, len(true))
        result[start:stop] = relative_l2(mass, true[start:stop], pred[start:stop])
    return result
