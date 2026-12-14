"""POD: сжатие полей в согласованной массе и обратная реконструкция.

    from eem.pod import PODBasis, SVDBasis, load_basis, pod_from_dataset

    basis = PODBasis.fit(fields, rank=32, mass=dataset.mass_matrix)
    c = basis.encode(fields)          # (n, 32) комплексных коэффициентов
    u = basis.decode(c)               # обратно в узлы
    print(basis.energy_ratio[-1], basis.orthogonal_defect())

Базис ортонормирован в ``⟨a,b⟩_M = a* M b``, поэтому ошибка усечения и ошибка
в коэффициентах — одна и та же величина. ``SVDBasis`` — тот же механизм, но с
раздельными базисами ``Re u`` и ``Im u`` (вариант SVD-SNO проекта). Готовые пакеты: NumPy/SciPy
(``numpy.linalg.eigh``/``svd``, разрежённые матрицы).
"""

from __future__ import annotations

from .basis import PODBasis, pod_from_dataset
from .svd import SVDBasis, load_basis

__all__ = ["PODBasis", "SVDBasis", "load_basis", "pod_from_dataset"]
