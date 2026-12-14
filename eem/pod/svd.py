"""SVD-базис: раздельные базисы для вещественной и мнимой частей поля.

Отличие от :class:`eem.pod.PODBasis` — в том, что ``u = u_Re + i u_Im``
раскладывается покомпонентно: ``u_Re ≈ mean_Re + Φ_Re c_Re``,
``u_Im ≈ mean_Im + Φ_Im c_Im``, причём ранги компонент могут различаться.
Так устроен SVD-SNO из ``paper/operators_band_2026/svd``.

Формально ``Φ_Re`` и ``Φ_Im`` — обычные POD/SVD-базисы в массе ``M``
(``center=True`` даёт центрированный вариант, ``center=False`` — чистый SVD).
Коэффициенты хранятся в одной комплексной таблице
``c = c_Re + i c_Im``, поэтому

* ``‖c‖² = ‖c_Re‖² + ‖c_Im‖²`` — ровно то, что нужно функции потерь;
* ``‖u − û‖²_M = ‖c − ĉ‖² + ‖r_⊥‖²_M`` — тождество остаётся точным, так как
  норма в ``M`` распадается на компоненты.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from ..utils.metrics import relative_l2
from .basis import PODBasis

__all__ = ["SVDBasis", "load_basis"]


def _ranks(rank) -> tuple[int, int]:
    if np.isscalar(rank):
        return int(rank), int(rank)
    values = tuple(int(value) for value in rank)
    if len(values) != 2:
        raise ValueError("rank должен быть числом или парой (rank_real, rank_imag)")
    return values


@dataclass
class SVDBasis:
    """Покомпонентный базис ``Re u`` / ``Im u`` с общим числом мод ``length``."""

    real: PODBasis
    imag: PODBasis
    mass: sparse.spmatrix | None = None

    # -- свойства ----------------------------------------------------------
    @property
    def rank_real(self) -> int:
        return self.real.rank

    @property
    def rank_imag(self) -> int:
        return self.imag.rank

    @property
    def length(self) -> int:
        """Длина таблицы коэффициентов (слотов SNO): ``max(rank_Re, rank_Im)``."""
        return max(self.rank_real, self.rank_imag)

    @property
    def rank(self) -> int:
        """Полное число коэффициентов: ``rank_Re + rank_Im``."""
        return self.rank_real + self.rank_imag

    @property
    def nodes(self) -> int:
        return self.real.nodes

    @property
    def mean(self) -> np.ndarray:
        return self.real.mean.real + 1j * self.imag.mean.real

    @property
    def singular_values(self) -> np.ndarray:
        return np.concatenate([self.real.singular_values, self.imag.singular_values])

    @property
    def total_energy(self) -> float:
        return float(self.real.total_energy + self.imag.total_energy)

    @property
    def energy_ratio(self) -> np.ndarray:
        if self.total_energy <= 0:
            return np.zeros(self.rank)
        return np.minimum(np.cumsum(self.singular_values ** 2) / self.total_energy, 1.0)

    def __len__(self) -> int:
        return self.rank

    # -- построение --------------------------------------------------------
    @classmethod
    def fit(cls, fields, rank=24, *, mass: sparse.spmatrix | None = None,
            center: bool = True, block: int = 128, seed: int = 2026) -> "SVDBasis":
        """Построить базисы компонент; ``rank`` — число или ``(rank_Re, rank_Im)``."""
        real_rank, imag_rank = _ranks(rank)
        fields = fields if isinstance(fields, np.ndarray) else np.asarray(fields)
        if fields.ndim != 2 or not all(fields.shape):
            raise ValueError("fields должен быть массивом (n_samples, nodes)")
        return cls(real=PODBasis.fit(fields.real, rank=real_rank, mass=mass, block=block,
                                     seed=seed, center=center),
                   imag=PODBasis.fit(fields.imag, rank=imag_rank, mass=mass, block=block,
                                     seed=seed, center=center),
                   mass=mass)

    # -- кодирование -------------------------------------------------------
    def encode(self, fields) -> np.ndarray:
        """``c = c_Re + i c_Im``, форма ``(n, length)`` (короткая часть — нули)."""
        fields = np.asarray(fields)
        single = fields.ndim == 1
        values = fields.reshape(-1, fields.shape[-1])
        if values.shape[1] != self.nodes:
            raise ValueError("Число узлов не совпадает с базисом")
        result = np.zeros((len(values), self.length), dtype=np.complex128)
        if self.rank_real:
            result[:, :self.rank_real] += self.real.encode(values.real)
        if self.rank_imag:
            result[:, :self.rank_imag] += 1j * self.imag.encode(values.imag)
        return result[0] if single else result

    def decode(self, coefficients) -> np.ndarray:
        """Поле ``mean + Φ_Re c_Re + i Φ_Im c_Im``."""
        coefficients = np.asarray(coefficients)
        single = coefficients.ndim == 1
        values = coefficients.reshape(-1, coefficients.shape[-1])
        if values.shape[1] != self.length:
            raise ValueError(f"Ожидалось {self.length} коэффициентов, "
                             f"получено {values.shape[1]}")
        real_part = (self.real.decode(values.real[:, :self.rank_real]).real
                     if self.rank_real else np.zeros((len(values), self.nodes)))
        imag_part = (self.imag.decode(values.imag[:, :self.rank_imag]).real
                     if self.rank_imag else np.zeros((len(values), self.nodes)))
        result = real_part + 1j * imag_part
        return result[0] if single else result

    def reconstruct(self, fields) -> np.ndarray:
        return self.decode(self.encode(fields))

    # -- диагностика -------------------------------------------------------
    def projection_error(self, fields, *, block: int = 64) -> np.ndarray:
        fields = np.asarray(fields)
        result = np.empty(len(fields))
        for start in range(0, len(fields), block):
            chunk = fields[start:start + block]
            result[start:start + len(chunk)] = relative_l2(self.mass, chunk,
                                                           self.reconstruct(chunk))
        return result

    def orthogonal_defect(self) -> float:
        return float(max(self.real.orthogonal_defect(), self.imag.orthogonal_defect()))

    def truncation_error(self) -> float:
        if self.total_energy <= 0:
            return 0.0
        kept = float(np.sum(self.singular_values ** 2))
        return float(np.sqrt(max(self.total_energy - kept, 0.0) / self.total_energy))

    # -- хранение ----------------------------------------------------------
    def to_arrays(self, prefix: str = "") -> dict:
        arrays = {f"{prefix}kind": np.asarray("svd")}
        arrays.update(self.real.to_arrays(f"{prefix}real_"))
        arrays.update(self.imag.to_arrays(f"{prefix}imag_"))
        return arrays

    def save(self, path: str | Path) -> Path:
        from ..utils.core import save_npz
        path = Path(path)
        save_npz(path, **self.to_arrays())
        return path

    @classmethod
    def from_arrays(cls, archive) -> "SVDBasis":
        real = PODBasis.from_arrays(archive, "real_")
        imag = PODBasis.from_arrays(archive, "imag_")
        return cls(real=real, imag=imag, mass=real.mass)

    @classmethod
    def load(cls, path: str | Path) -> "SVDBasis":
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls.from_arrays(archive)

    def describe(self) -> dict:
        return {"rank": int(self.rank), "rank_real": int(self.rank_real),
                "rank_imag": int(self.rank_imag), "length": int(self.length),
                "nodes": int(self.nodes), "kind": "svd",
                "energy": float(self.energy_ratio[-1]) if self.rank else None,
                "truncation_error": float(self.truncation_error()),
                "orthogonality_defect": float(self.orthogonal_defect())}


def load_basis(path: str | Path):
    """Прочитать ``.npz`` с базисом: ``PODBasis`` (kind="pod") или ``SVDBasis``."""
    with np.load(Path(path), allow_pickle=False) as archive:
        kind = str(archive["kind"]) if "kind" in archive.files else "pod"
        if kind == "svd":
            return SVDBasis.from_arrays(archive)
        return PODBasis.from_arrays(archive)
