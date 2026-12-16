"""EEM: многомасштабное МКЭ-рассеяние + POD/SNO-нейрооператор.

Всё доступно прямо из ноутбука как единый пакет::

    import eem

    mesh = eem.fem.load_mesh("gmsfem/meshes/fine_n20_h0p04.msh")
    material = eem.fem.material_from_case(mesh, "notebook")
    solver = eem.fem.HelmholtzSolver(mesh)
    u_s = solver.solve(material, k=1.0, direction=(1.0, 0.0))

    dataset = eem.datasets.load_dataset("data/scattering_k0_20")
    basis = eem.pod.PODBasis.fit(dataset.u_scat[dataset.split_indices()[0]], rank=24,
                                 mass=dataset.mass_matrix)
    operator = eem.models.PODOperator.fit(dataset, eem.models.OperatorConfig(rank=24))
    print(operator.evaluate(dataset, "test")["mean"])

    eem.verify.run_all(mesh, material)      # независимые проверки
    eem.viz.plot_fields(mesh, {"u_s": u_s})  # рисунки

Структура пакета:

* :mod:`eem.fem` — модель МКЭ (сетка, материалы, P1-матрицы), прямой солвер,
  многомасштабная (GMsFEM) редукция;
* :mod:`eem.datasets` — рецепт, планирование, генерация и загрузка датасетов
  в каталог ``data/``;
* :mod:`eem.pod` — базисы в согласованной массе ``M``: ``PODBasis``
  (комплексный) и ``SVDBasis`` (``Re``/``Im`` раздельно);
* :mod:`eem.sno` — спектральные слои, SNO и многомасштабный коэффициентный
  SNO (несколько ветвей с обучаемыми масштабами) (``torch``);
* :mod:`eem.models` — сборка ``encoder → model → decoder`` и обучение;
* :mod:`eem.utils` — самописные утилиты: ``core`` (ввод-вывод, split, seed,
  окружение) и ``metrics`` (единственная метрика пакета);
* :mod:`eem.viz` — визуализация;
* :mod:`eem.verify` — независимая проверка (DOLFINx/PETSc, эталоны, аудит).

Полное изложение с формулами — ``eem/manual/main.pdf`` (``make eem-manual``);
карта кода — ``eem/architecture.md``. Подмодули импортируются лениво, поэтому
``import eem`` не тянет DOLFINx, Gmsh или PyTorch.
"""

from __future__ import annotations

import importlib

__version__ = "0.4.0"

_SUBMODULES = ("fem", "datasets", "pod", "sno", "models", "utils", "viz", "verify", "gmsfem")

__all__ = list(_SUBMODULES) + ["__version__"]


def __getattr__(name: str):
    """Ленивая загрузка подмодулей: ``eem.pod``, ``eem.models``, ..."""
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
