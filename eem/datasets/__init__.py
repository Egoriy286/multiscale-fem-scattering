"""Датасеты решений МКЭ в корневом каталоге ``data/``.

Пайплайн (внутри контейнера ``dolfinx-complex``)::

    python3 -m eem.datasets plan     --output data/scattering_100x8
    python3 -m eem.datasets generate --output data/scattering_100x8
    python3 -m eem.datasets inspect  --output data/scattering_100x8
    python3 -m eem.datasets multiscale --output data/scattering_100x8 \
        --n-coarse 10 --modes 16 --basis-type 2

Импорт пакета не запускает Gmsh/DOLFINx: тяжёлые зависимости подключаются
только при генерации.
"""

from __future__ import annotations

from .config import (DEFAULT_OUTPUT, DatasetConfig, load_config, plan_dataset,
                     recipe_matches, validate_config)
from .generation import generate_dataset, generate_multiscale_fields, make_queries, multiscale_spec
from .loading import ScatteringData, inspect_dataset, load_dataset

__all__ = [
    "DatasetConfig", "DEFAULT_OUTPUT", "ScatteringData", "generate_dataset",
    "generate_multiscale_fields", "inspect_dataset", "load_config", "load_dataset",
    "make_queries", "multiscale_spec", "plan_dataset", "recipe_matches",
    "validate_config",
]
