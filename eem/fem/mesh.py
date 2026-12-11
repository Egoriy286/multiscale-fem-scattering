"""Построение и кэширование мелких сеток для задачи рассеяния.

Единственный источник CAD — ``gmsfem/geo/scattering.geo`` (24 круговых
включения и разбиение квадрата на крупные ячейки внутри BooleanFragments).
Генерация делегируется :func:`gmsfem.geometry.generate_mesh`, который пишет
рядом ``.mesh_info.json`` с контрольными суммами и параметрами; повторный
вызов с теми же параметрами просто читает кэш.

Мелкая сетка обязана быть согласована с крупной: рёбра крупных ячеек входят в
CAD и поэтому присутствуют в мелкой сетке. Несогласованная сетка отвергается
проверкой :meth:`eem.fem.model.FineMesh.coarse_of_cell`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

__all__ = ["build_mesh", "ensure_mesh", "reference_mesh", "REPO_ROOT", "MESHES_DIR"]

REPO_ROOT = Path(__file__).resolve().parents[2]
MESHES_DIR = REPO_ROOT / "gmsfem" / "meshes"


def build_mesh(output_path: str | Path, *, h: float = 0.04, n_coarse: int = 10,
               reference: bool = False) -> Path:
    """Создать (или прочитать из кэша) согласованную треугольную сетку ``.msh``."""
    from gmsfem.geometry import generate_mesh

    return generate_mesh(Path(output_path), n_coarse=int(n_coarse), h=float(h),
                         reference=bool(reference))


def reference_mesh(output_path: str | Path | None = None, *,
                   n_coarse: int = 20) -> Path:
    """Скопировать готовую эталонную сетку проекта в ``output_path``.

    Без ``output_path`` возвращается путь к эталону в репозитории. Копия
    используется датасетами, чтобы артефакт был самодостаточным.
    """
    source = MESHES_DIR / "reference_n20_h0p04.msh"
    if not source.exists():
        raise FileNotFoundError(f"Эталонная сетка не найдена: {source}")
    if output_path is None:
        return source
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    return target


def ensure_mesh(output_path: str | Path, *, h: float = 0.04, n_coarse: int = 10,
                reference: bool = False) -> Path:
    """Датасетный helper: копия эталона либо генерация CAD-сетки с кэшем."""
    if reference:
        return reference_mesh(output_path, n_coarse=n_coarse)
    return build_mesh(output_path, h=h, n_coarse=n_coarse)
