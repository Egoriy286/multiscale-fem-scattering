"""POD-базис в согласованной массе M (комплексный, эрмитова задача).

Пространство: ``u ≈ mean + Φ c``, где столбцы ``Φ`` ортонормированы в
скалярном произведении ``⟨a, b⟩_M = a* M b`` (``Φ* M Φ = I``). Тогда

    c(u) = Φ* M u,        ‖u − (mean + Φ c)‖_M² = ‖r‖_M²,

где ``r`` — ортогональная в ``M`` невязка усечения. Поэтому относительная
L2-ошибка поля равна ``sqrt(‖c_true − c‖² + ‖r‖²) / ‖u‖`` и может считаться в
пространстве коэффициентов — это использует обучение в :mod:`eem.models`.

Вычислительная схема. Снимки не материализуются целиком: матрица Грама
``S = X* M X`` (размер ``n_samples × n_samples``, ``X = u − mean``) и сами моды
собираются блоками по снимкам, поэтому память ограничена
``O(block · nodes) + O(n²)``. Задача решается как эрмитова
``eigh(S)``, моды — ``Φ = X* V Λ^{-1/2}``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

__all__ = ["PODBasis", "pod_from_dataset"]


def _mass_product(mass, values: np.ndarray) -> np.ndarray:
    """``M @ values`` для ``(nodes,)`` и ``(nodes, k)``; без массы — тождество."""
    return values if mass is None else np.asarray(mass @ values)


@dataclass
class PODBasis:
    """Ортонормированный в ``M`` POD-базис с сохранённой метрикой."""

    mean: np.ndarray
    modes: np.ndarray
    singular_values: np.ndarray
    mass: sparse.spmatrix | None = None
    total_energy: float = 0.0
    method: str = "gram"
    diagnostics: dict | None = None

    # -- свойства ----------------------------------------------------------
    @property
    def rank(self) -> int:
        return self.modes.shape[1]

    @property
    def nodes(self) -> int:
        return int(self.mean.size)

    @property
    def length(self) -> int:
        """Длина таблицы коэффициентов (для POD совпадает с рангом)."""
        return self.rank

    @property
    def energy_ratio(self) -> np.ndarray:
        """Накопленная доля энергии мод (по убыванию)."""
        if self.total_energy <= 0:
            return np.zeros(self.rank)
        return np.minimum(np.cumsum(self.singular_values ** 2) / self.total_energy, 1.0)

    def __len__(self) -> int:
        return self.rank

    # -- построение --------------------------------------------------------
    @classmethod
    def fit(cls, fields, rank: int = 32, *, mass: sparse.spmatrix | None = None,
            block: int = 128, seed: int = 2026, center: bool = True,
            tolerance: float | None = None) -> "PODBasis":
        """Построить POD по снимкам ``fields`` формы ``(n_samples, nodes)``.

        ``rank`` — максимальное число мод; фактический ранг может быть меньше,
        если соответствующие собственные значения на уровне машинной
        точности. ``block`` ограничивает память при большом числе снимков.
        """
        fields = fields if isinstance(fields, np.ndarray) else np.asarray(fields)
        if fields.ndim != 2 or not all(fields.shape):
            raise ValueError("fields должен быть массивом (n_samples, nodes)")
        if isinstance(rank, bool) or int(rank) != rank or rank < 0:
            raise ValueError("rank должен быть неотрицательным целым")
        if isinstance(block, bool) or int(block) != block or block < 1:
            raise ValueError("block должен быть целым >= 1")
        samples, nodes = fields.shape
        if mass is not None:
            if mass.shape != (nodes, nodes):
                raise ValueError("Матрица масс не согласована с числом узлов")
            if np.iscomplexobj(mass):
                raise ValueError("Нужна вещественная симметричная матрица масс")
        mean = (np.asarray(fields.mean(axis=0), dtype=np.complex128) if center
                else np.zeros(nodes, dtype=np.complex128))
        total = 0.0
        for start in range(0, samples, block):
            chunk = cls._centred(fields, mean, start, start + block)
            total += float(np.real(np.sum(chunk.conj() * _mass_product(mass, chunk.T).T)))
        rank = int(min(rank, samples))
        empty = cls(mean, np.zeros((nodes, 0), np.complex128), np.zeros(0), mass, total,
                    "gram", {"rank": 0, "samples": int(samples), "nodes": int(nodes)})
        if rank == 0 or total == 0:
            return empty
        gram = cls._gram(fields, mean, mass, block)
        values, vectors = np.linalg.eigh((gram + gram.conj().T) / 2)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        floor = (tolerance if tolerance is not None else
                 np.finfo(np.float64).eps * max(samples, 1) * values[0])
        keep = np.flatnonzero(values > floor)[:rank]
        if not len(keep):
            return empty
        modes = cls._modes(fields, mean, vectors[:, keep], values[keep], block)
        diagnostics = {"rank": int(len(keep)),
                       "mean_orthogonality": float(np.max(np.abs(modes.conj().T @ _mass_product(mass, modes) - np.eye(len(keep))))),
                       "gram_residual": float(np.linalg.norm(gram @ vectors[:, :len(keep)] - vectors[:, :len(keep)] * values[keep])
                                              / max(np.linalg.norm(gram), 1e-300)),
                       "samples": int(samples), "nodes": int(nodes),
                       "discarded_eigenvalue": float(values[keep[-1] + 1]) if len(keep) < len(values) else 0.0}
        return cls(mean, modes, np.sqrt(values[keep]), mass, total,
                   "gram" if center else "svd", diagnostics)

    @staticmethod
    def _centred(fields, mean, start: int, stop: int) -> np.ndarray:
        return np.asarray(fields[start:stop], dtype=np.complex128) - mean

    @classmethod
    def _gram(cls, fields, mean, mass, block: int) -> np.ndarray:
        """``S[i, j] = ⟨X_i, X_j⟩_M`` по блокам снимков."""
        samples = len(fields)
        gram = np.zeros((samples, samples), dtype=np.complex128)
        for i in range(0, samples, block):
            left = cls._centred(fields, mean, i, i + block)
            for j in range(i, samples, block):
                right = cls._centred(fields, mean, j, j + block)
                product = np.conjugate(left) @ _mass_product(mass, right.T)
                gram[i:i + len(left), j:j + len(right)] = product
                gram[j:j + len(right), i:i + len(left)] = product.conj().T
        return gram

    @classmethod
    def _modes(cls, fields, mean, vectors, values, block: int) -> np.ndarray:
        """``Φ = X* V Λ^{-1/2}`` блоками: каждая мода — комбинация снимков."""
        nodes = mean.size
        modes = np.zeros((nodes, vectors.shape[1]), dtype=np.complex128)
        for start in range(0, len(fields), block):
            chunk = cls._centred(fields, mean, start, start + block)
            # Φ = Xᵀ V Λ^{-1/2}: мода — комбинация снимков без сопряжения.
            modes += chunk.T @ vectors[start:start + len(chunk)]
        return modes / np.sqrt(values)[None, :]

    # -- кодирование -------------------------------------------------------
    def encode(self, fields) -> np.ndarray:
        """Коэффициенты ``c = Φ* M (u − mean)`` для ``(n, nodes)`` или ``(nodes,)``."""
        fields = np.asarray(fields)
        single = fields.ndim == 1
        values = fields.reshape(-1, fields.shape[-1])
        if values.shape[1] != self.nodes:
            raise ValueError("Число узлов не совпадает с базисом")
        if not self.rank:
            result = np.zeros((len(values), 0), dtype=np.complex128)
        else:
            weighted = _mass_product(self.mass, (values - self.mean).T).T
            result = weighted @ np.conjugate(self.modes)
        return result[0] if single else result

    def decode(self, coefficients) -> np.ndarray:
        """Поле ``mean + Φ c`` для ``(n, rank)`` или ``(rank,)``."""
        coefficients = np.asarray(coefficients)
        single = coefficients.ndim == 1
        values = coefficients.reshape(-1, coefficients.shape[-1])
        if values.shape[1] != self.rank:
            raise ValueError(f"Ожидалось {self.rank} коэффициентов, получено {values.shape[1]}")
        result = self.mean[None, :] + values @ self.modes.T
        return result[0] if single else result

    def reconstruct(self, fields) -> np.ndarray:
        """Проекция полей на базис (``encode`` → ``decode``)."""
        return self.decode(self.encode(fields))

    # -- диагностика -------------------------------------------------------
    def projection_error(self, fields, *, block: int = 64) -> np.ndarray:
        """Относительная L2-ошибка усечения POD для каждого снимка."""
        from ..utils.metrics import relative_l2
        fields = np.asarray(fields)
        result = np.empty(len(fields))
        for start in range(0, len(fields), block):
            chunk = fields[start:start + block]
            result[start:start + len(chunk)] = relative_l2(self.mass, chunk, self.reconstruct(chunk))
        return result

    def orthogonal_defect(self) -> float:
        """``‖Φ* M Φ − I‖_max``: проверка ортонормированности."""
        if not self.rank:
            return 0.0
        gram = self.modes.conj().T @ _mass_product(self.mass, self.modes)
        return float(np.max(np.abs(gram - np.eye(self.rank))))

    def truncation_error(self) -> float:
        """Ожидаемая относительная ошибка ``sqrt(1 − доля энергии)``."""
        if self.total_energy <= 0:
            return 0.0
        kept = float(np.sum(self.singular_values ** 2))
        return float(np.sqrt(max(self.total_energy - kept, 0.0) / self.total_energy))

    # -- хранение ----------------------------------------------------------
    def to_arrays(self, prefix: str = "") -> dict:
        """Поля базиса для ``.npz`` (``prefix`` — для покомпонентных базисов)."""
        arrays = {f"{prefix}mean": self.mean, f"{prefix}modes": self.modes,
                  f"{prefix}singular_values": self.singular_values,
                  f"{prefix}total_energy": np.asarray(self.total_energy),
                  f"{prefix}method": np.asarray(self.method)}
        if self.mass is not None:
            mass = self.mass.tocsr()
            arrays.update({f"{prefix}mass_data": mass.data,
                           f"{prefix}mass_indices": mass.indices,
                           f"{prefix}mass_indptr": mass.indptr,
                           f"{prefix}mass_shape": np.asarray(mass.shape)})
        return arrays

    @classmethod
    def from_arrays(cls, archive, prefix: str = "") -> "PODBasis":
        mass = None
        if f"{prefix}mass_data" in archive:
            mass = sparse.csr_matrix((archive[f"{prefix}mass_data"],
                                      archive[f"{prefix}mass_indices"],
                                      archive[f"{prefix}mass_indptr"]),
                                     shape=tuple(archive[f"{prefix}mass_shape"]))
        return cls(mean=archive[f"{prefix}mean"], modes=archive[f"{prefix}modes"],
                   singular_values=archive[f"{prefix}singular_values"], mass=mass,
                   total_energy=float(archive[f"{prefix}total_energy"]),
                   method=str(archive[f"{prefix}method"]))

    def save(self, path: str | Path) -> Path:
        """Сохранить базис в ``.npz`` (среднее, моды, σ, масса)."""
        from ..utils.core import save_npz
        path = Path(path)
        save_npz(path, kind=np.asarray("pod"), **self.to_arrays())
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PODBasis":
        """Прочитать базис, сохранённый :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls.from_arrays(archive)

    def describe(self) -> dict:
        return {"rank": int(self.rank), "nodes": int(self.nodes), "method": self.method,
                "energy": float(self.energy_ratio[-1]) if self.rank else None,
                "truncation_error": float(self.truncation_error()),
                "orthogonality_defect": float(self.orthogonal_defect()),
                "singular_values": self.singular_values.tolist()}


def pod_from_dataset(dataset, *, rank: int = 32, split: str | int = "train",
                     field: str = "u_scat", **kwargs) -> PODBasis:
    """POD по снимкам датасета (по умолчанию только train)."""
    if isinstance(split, str):
        split = {"train": 0, "validation": 1, "test": 2}[split]
    indices = np.arange(len(dataset)) if split is None else dataset.split_indices()[int(split)]
    if not len(indices):
        raise ValueError("Пустой split")
    fields = np.asarray(getattr(dataset, field))[indices]
    return PODBasis.fit(fields, rank=rank, mass=dataset.mass_matrix, **kwargs)
