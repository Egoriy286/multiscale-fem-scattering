"""Атомарная запись артефактов и контрольные суммы.

Все записи идут через временный файл и ``replace``: прерванная генерация не
может оставить «валидный», но недописанный файл. Большие поля пишутся в
``.npy``-memmap, поэтому расчёт можно продолжить после сбоя.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ["sha256", "write_json", "read_json", "save_npy", "save_npz",
           "open_memmap", "atomic_path"]


def sha256(path: str | Path) -> str:
    """SHA256 файла (потоково, без загрузки в память)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_path(path: str | Path) -> Path:
    """Путь временного файла рядом с целевым."""
    path = Path(path)
    return path.with_name(path.name + ".tmp")


def write_json(path: str | Path, value) -> None:
    """Атомарно записать JSON с отказом от NaN/Infinity."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = atomic_path(path)
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def save_npy(path: str | Path, values: np.ndarray) -> None:
    """Атомарно записать ``.npy`` без pickle."""
    path = Path(path)
    temporary = atomic_path(path)
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(values), allow_pickle=False)
    temporary.replace(path)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    """Атомарно записать несжатый ``.npz`` (быстро для больших таблиц)."""
    path = Path(path)
    temporary = atomic_path(path)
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
            raise ValueError(f"{path.name}: ожидались shape={tuple(shape)}, "
                             f"dtype={np.dtype(dtype)}; получено {array.shape}, {array.dtype}")
        return array
    return np.lib.format.open_memmap(path, mode="w+", shape=tuple(shape), dtype=dtype)
