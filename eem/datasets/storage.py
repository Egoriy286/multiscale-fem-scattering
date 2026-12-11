"""Атомарная запись артефактов датасета и разбиение групп на split.

Все записи выполняются через временный файл и ``replace``: прерванная
генерация не может оставить «валидный», но недописанный файл. Большие поля
пишутся в ``.npy`` memmap по частотам, поэтому генерацию можно продолжить
после любого сбоя.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["sha256", "write_json", "read_json", "save_npy", "save_npz",
           "open_memmap", "group_split"]


def sha256(path: str | Path) -> str:
    """SHA256 файла (потоково, без загрузки в память)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, value) -> None:
    """Атомарно записать JSON с отказом от NaN/Infinity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def save_npy(path: str | Path, values: np.ndarray) -> None:
    """Атомарно записать ``.npy`` без pickle."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(values), allow_pickle=False)
    temporary.replace(path)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    """Атомарно записать несжатый ``.npz`` (быстро для больших таблиц)."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def open_memmap(path: str | Path, shape: tuple[int, ...], dtype=np.complex128,
                mode: str = "r+"):
    """Открыть (при необходимости создать) memmap нужной формы и типа."""
    path = Path(path)
    if path.exists():
        array = np.load(path, mmap_mode=mode, allow_pickle=False)
        if array.shape != tuple(shape) or array.dtype != np.dtype(dtype):
            raise ValueError(f"{path.name}: ожидались shape={shape}, dtype={np.dtype(dtype)}, "
                             f"получено shape={array.shape}, dtype={array.dtype}")
        return array
    return np.lib.format.open_memmap(path, mode="w+", shape=tuple(shape), dtype=dtype)


def group_split(group_ids: np.ndarray, fractions=(0.67, 0.17, 0.16), seed: int = 2026) -> np.ndarray:
    """Разбиение по группам: 0 — train, 1 — validation, 2 — test.

    Группы перемешиваются целиком, поэтому одна среда (или одна частота) не
    попадает одновременно в разные split. Младшие ``floor(fraction*groups)``
    группы уходят в train/validation, остаток — в test.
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
