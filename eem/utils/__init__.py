"""Самописные общие утилиты пакета ``eem``.

* :mod:`.metrics` — согласованная P1 L2-норма и относительная ошибка;
* :mod:`.io` — атомарная запись, memmap полей, sha256;
* :mod:`.splits` — разбиение по группам и проверка утечки;
* :mod:`.seeding` — детерминизм numpy/torch;
* :mod:`.runtime` — устройство torch, потоки BLAS, сводка окружения.

Всё остальное в пакете — готовые библиотеки (DOLFINx, SciPy, NumPy, PyTorch);
самописного кода вне ``utils`` по возможности нет.
"""

from __future__ import annotations

from .io import open_memmap, read_json, save_npy, save_npz, sha256, write_json
from .metrics import mass_norm2, mass_norms, relative_l2, relative_l2_batched
from .runtime import configure_threads, describe_runtime, pick_device, torch_available
from .seeding import RNG, default_generator, set_seed
from .splits import SPLIT_NAMES, group_leakage, group_split

__all__ = [
    "RNG", "SPLIT_NAMES", "configure_threads", "default_generator",
    "describe_runtime", "group_leakage", "group_split", "mass_norm2", "mass_norms",
    "open_memmap", "pick_device", "read_json", "relative_l2", "relative_l2_batched",
    "save_npy", "save_npz", "set_seed", "sha256", "torch_available", "write_json",
]
