"""Окружение вычислений: устройство torch, потоки BLAS, тип точности."""

from __future__ import annotations

import os

import numpy as np

__all__ = ["pick_device", "configure_threads", "torch_available", "describe_runtime"]


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def pick_device(prefer: str | None = None) -> str:
    """``'auto'`` → cuda при наличии, иначе cpu; явное значение возвращается как есть."""
    if prefer and prefer != "auto":
        return prefer
    try:
        import torch
    except ImportError:  # pragma: no cover - окружение без torch
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def configure_threads(count: int | None = None) -> int:
    """Ограничить потоки BLAS/torch (в контейнере по умолчанию 1)."""
    if count is None:
        count = int(os.environ.get("EEM_THREADS", "1"))
    count = max(1, int(count))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(count)
    try:
        import torch
        torch.set_num_threads(count)
    except ImportError:  # pragma: no cover
        pass
    return count


def describe_runtime() -> dict:
    """Краткая сводка окружения для отчётов и ноутбуков."""
    info = {"numpy": np.__version__, "torch": None, "device": "cpu",
            "threads": int(os.environ.get("OMP_NUM_THREADS", "1"))}
    try:
        import torch
        info["torch"] = torch.__version__
        info["device"] = pick_device()
        info["threads"] = torch.get_num_threads()
    except ImportError:  # pragma: no cover
        pass
    return info
