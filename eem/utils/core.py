"""Служебный слой пакета: атомарный ввод-вывод, split, детерминизм, окружение.

Всё самописное вне ``eem.utils`` сведено к минимуму: остальное — готовые
библиотеки (DOLFINx, SciPy, NumPy, PyTorch).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

__all__ = ["SPLIT_NAMES", "configure_threads", "default_generator", "describe_runtime",
           "group_leakage", "group_split", "open_memmap", "pick_device", "read_json",
           "save_npy", "save_npz", "set_seed", "sha256", "torch_available", "write_json"]

SPLIT_NAMES = ("train", "validation", "test")


# --- ввод-вывод: временный файл + replace, поэтому сбой не оставляет мусора ---
def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


def save_npy(path: str | Path, values: np.ndarray) -> None:
    path = Path(path)
    temporary = _temporary(path)
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(values), allow_pickle=False)
    temporary.replace(path)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    temporary = _temporary(path)
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


def open_memmap(path: str | Path, shape: tuple[int, ...], dtype=np.complex128, mode: str = "r+"):
    """memmap нужной формы; существующий файл проверяется на форму и тип."""
    path = Path(path)
    if path.exists():
        array = np.load(path, mmap_mode=mode, allow_pickle=False)
        if array.shape != tuple(shape) or array.dtype != np.dtype(dtype):
            raise ValueError(f"{path.name}: ожидались shape={tuple(shape)}, "
                             f"dtype={np.dtype(dtype)}; получено {array.shape}, {array.dtype}")
        return array
    return np.lib.format.open_memmap(path, mode="w+", shape=tuple(shape), dtype=dtype)


# --- разбиение по группам: одна частота/среда целиком в одном split ---
def group_split(group_ids: np.ndarray, fractions=(0.67, 0.17, 0.16), seed: int = 2026) -> np.ndarray:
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
    """Сколько раз одна группа попала в разные split (0 — утечки нет)."""
    split, group_ids = np.asarray(split), np.asarray(group_ids)
    return int(max(len(np.unique(split[group_ids == group])) - 1
                   for group in np.unique(group_ids)))


# --- детерминизм и окружение ---
def set_seed(seed: int = 2026, *, deterministic: bool = True) -> int:
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:                      # окружение без torch
        return seed
    torch.manual_seed(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    return seed


def default_generator(seed: int = 2026) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def pick_device(prefer: str | None = None) -> str:
    if prefer and prefer != "auto":
        return prefer
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_threads(count: int | None = None) -> int:
    """Ограничить потоки BLAS/torch (в контейнере по умолчанию 1)."""
    count = max(1, int(count if count is not None else os.environ.get("EEM_THREADS", "1")))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(count)
    try:
        import torch
        torch.set_num_threads(count)
    except ImportError:
        pass
    return count


def describe_runtime() -> dict:
    info = {"numpy": np.__version__, "torch": None, "device": "cpu",
            "threads": int(os.environ.get("OMP_NUM_THREADS", "1"))}
    try:
        import torch
        info.update(torch=torch.__version__, device=pick_device(),
                    threads=torch.get_num_threads())
    except ImportError:
        pass
    return info
