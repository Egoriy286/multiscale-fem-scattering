"""Визуализация МКЭ-полей, материалов и крупного базиса (matplotlib).

Все функции принимают ``ax`` (для компоновки панелей) и возвращают
``matplotlib.figure.Figure``; :func:`save_figure` пишет PNG. Модуль не
импортирует DOLFINx: на вход подаются ``FineMesh``/``CoarseSpace`` или голые
массивы, поэтому рисунки строятся и в ноутбуке, и в скрипте.

Быстрый старт::

    from eem import viz
    fig = viz.plot_fields(mesh, {"u_s": u_s, "u_tot": u_total}, part="real")
    viz.save_figure(fig, "figures/fields.png")
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "FIELD_PARTS", "triangulation", "plot_materials", "plot_coarse_grid",
    "plot_field", "plot_fields", "plot_error", "plot_coarse_basis",
    "plot_spectrum", "plot_convergence", "save_figure",
]

FIELD_PARTS = {
    "real": np.real,
    "imag": np.imag,
    "abs": np.abs,
    "angle": np.angle,
}


def _pyplot():
    """pyplot с Agg-backend вне ноутбука (в контейнере нет дисплея).

    Интерактивные backend-ы (``inline``, ``nbagg``, ``ipympl``) не
    переключаются: иначе рисунки в Jupyter не попадут в вывод ячейки.
    """
    import matplotlib
    backend = matplotlib.get_backend().lower()
    interactive = any(token in backend for token in
                      ("inline", "nbagg", "ipympl", "widget", "notebook"))
    if not backend.startswith("agg") and not interactive:
        try:
            matplotlib.use("Agg")
        except Exception:  # pragma: no cover - backend уже выбран
            pass
    import matplotlib.pyplot as plt
    return plt


def triangulation(mesh) -> "object":
    """Триангуляция matplotlib из ``FineMesh``/``ScatteringData``."""
    from matplotlib.tri import Triangulation
    return Triangulation(np.asarray(mesh.coordinates)[:, 0], np.asarray(mesh.coordinates)[:, 1],
                         np.asarray(mesh.triangles))


def _new_axes(ax, figsize):
    if ax is not None:
        return ax.figure, ax
    plt = _pyplot()
    return plt.subplots(figsize=figsize)


def _circle_array(mesh, circles):
    """Контуры включений: явный массив ``(n,>=3)``, ``mesh.circles`` или ``None``."""
    if circles is None or circles is False:
        return None
    if circles is True:
        return getattr(mesh, "circles", None)
    return np.asarray(circles)


def _finish(ax, *, title=None, coarse_lines=None, circles=None, ticks=True,
            extent=(-2.05, 2.05, -2.05, 2.05)):
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    if coarse_lines is not None:
        for value in coarse_lines:
            ax.axvline(value, color="0.25", lw=0.6, alpha=0.8)
            ax.axhline(value, color="0.25", lw=0.6, alpha=0.8)
    if circles is not None:
        from matplotlib.patches import Circle
        for x, y, radius, *_ in np.atleast_2d(np.asarray(circles, dtype=float)):
            ax.add_patch(Circle((x, y), radius, fill=False, ec="0.1", lw=0.4, alpha=0.6))
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def _coarse_lines(n_coarse):
    """Внутренние линии крупной сетки для оверлея."""
    if n_coarse is None:
        return None
    return np.linspace(-2.0, 2.0, int(n_coarse) + 1)[1:-1]


def _cell_scalars(material, mesh, field):
    if material is None or field is None:
        return np.asarray(mesh.cell_tags, dtype=float), "material tag"
    values = getattr(material, f"{field}_cells", None)
    if values is None and isinstance(material, dict):
        values = material[field]
    if values is None and np.asarray(material).ndim == 1:
        values = material
    if values is None:
        raise ValueError(f"В материале нет поля {field!r}")
    label = {"alpha": r"$\alpha$", "n": r"$n$"}.get(field, field)
    return np.asarray(values, dtype=float), label


def plot_materials(mesh, material=None, *, field: str | None = "alpha", ax=None,
                   title: str | None = None, cmap: str = "viridis",
                   coarse: int | None = None, circles=True, figsize=(6.0, 5.2)):
    """Карта коэффициентов (``alpha``/``n``) или тегов на треугольниках.

    ``coarse=n_coarse`` добавляет линии крупной сетки; ``circles`` — контуры
    включений (``True`` берёт ``mesh.circles``, если он есть).
    """
    figure, ax = _new_axes(ax, figsize)
    values, label = _cell_scalars(material, mesh, field)
    coordinates = np.asarray(mesh.coordinates)
    artist = ax.tripcolor(coordinates[:, 0], coordinates[:, 1], np.asarray(mesh.triangles),
                          facecolors=values, cmap="tab20" if field is None else cmap,
                          shading="flat", edgecolors="none")
    figure.colorbar(artist, ax=ax, shrink=0.8, label=label)
    _finish(ax, title=title or f"Материал: {label}", coarse_lines=_coarse_lines(coarse),
            circles=_circle_array(mesh, circles))
    return figure


def plot_coarse_grid(mesh, n_coarse: int, *, ax=None, title: str | None = None,
                     circles=None, show_fine: bool = True, figsize=(6.0, 5.2)):
    """Мелкая сетка и границы крупных ячеек (визуальная проверка согласованности)."""
    mesh.coarse_of_cell(int(n_coarse))  # отвергает несогласованную сетку
    figure, ax = _new_axes(ax, figsize)
    coordinates = np.asarray(mesh.coordinates)
    if show_fine:
        ax.triplot(coordinates[:, 0], coordinates[:, 1], np.asarray(mesh.triangles),
                   color="0.8", lw=0.2)
    _finish(ax, title=title or f"Мелкая сетка и крупная {int(n_coarse)}×{int(n_coarse)}",
            coarse_lines=_coarse_lines(n_coarse), circles=_circle_array(mesh, circles))
    return figure


def plot_field(mesh, values, *, part: str = "real", ax=None, title: str | None = None,
               cmap: str | None = None, levels: int = 60, colorbar: bool = True,
               symmetric: bool | None = None, circles=None, figsize=(6.0, 5.2)):
    """Цветная карта комплексного поля в узлах (``real``/``imag``/``abs``/``angle``)."""
    if part not in FIELD_PARTS:
        raise ValueError(f"part должен быть одним из {tuple(FIELD_PARTS)}")
    values = np.asarray(values)
    if values.shape != (len(mesh.coordinates),):
        raise ValueError("Поле должно быть вектором значений в узлах сетки")
    data = FIELD_PARTS[part](values)
    symmetric = part in ("real", "imag") if symmetric is None else symmetric
    figure, ax = _new_axes(ax, figsize)
    cmap = cmap or ("RdBu_r" if symmetric else ("twilight" if part == "angle" else "viridis"))
    options = {}
    if symmetric:
        limit = float(np.max(np.abs(data))) or 1.0
        options.update(vmin=-limit, vmax=limit)
    artist = ax.tricontourf(triangulation(mesh), data, levels=levels, cmap=cmap, **options)
    if colorbar:
        figure.colorbar(artist, ax=ax, shrink=0.8, label=part)
    _finish(ax, title=title, circles=_circle_array(mesh, circles))
    return figure


def plot_fields(mesh, fields: dict, *, part: str = "real", ncols: int = 2,
                panel_size=(5.0, 4.4), cmap: str | None = None, circles=None):
    """Панель полей с подписями (общая функция ``plot_field`` для каждой панели)."""
    if not fields:
        raise ValueError("Нужен хотя бы один массив полей")
    shapes = {np.asarray(values).shape for values in fields.values()}
    if shapes != {(len(mesh.coordinates),)}:
        raise ValueError("Все поля должны быть векторами в узлах сетки")
    plt = _pyplot()
    rows = int(np.ceil(len(fields) / ncols))
    figure, axes = plt.subplots(rows, ncols, figsize=(panel_size[0] * ncols,
                                                      panel_size[1] * rows), squeeze=False,
                                layout="constrained")
    for index, (name, values) in enumerate(fields.items()):
        plot_field(mesh, values, part=part, ax=axes.flat[index], title=name,
                   cmap=cmap, circles=circles)
    for ax in axes.flat[len(fields):]:
        ax.set_visible(False)
    return figure


def plot_error(mesh, true, pred, *, ax=None, title: str | None = None,
               relative: bool = True, figsize=(6.0, 5.2), circles=None):
    """Карта поточечной ошибки ``|pred - true|`` (в долях ``max|true|``)."""
    true = np.asarray(true)
    pred = np.asarray(pred)
    if true.shape != pred.shape:
        raise ValueError("Эталон и приближение должны быть одной формы")
    data = np.abs(pred - true)
    if relative:
        scale = float(np.max(np.abs(true)))
        data = data / (scale if scale > 0 else 1.0)
    figure, ax = _new_axes(ax, figsize)
    artist = ax.tricontourf(triangulation(mesh), data, levels=60, cmap="magma")
    figure.colorbar(artist, ax=ax, shrink=0.8,
                    label=("|ошибка| / max|эталон|" if relative else "|ошибка|"))
    _finish(ax, title=title or "Поточечная ошибка", circles=_circle_array(mesh, circles))
    return figure


def plot_coarse_basis(mesh, space, vertex: int, modes: int = 4, *, part: str = "real",
                      panel_size=(4.2, 3.6), circle=None, cmap: str = "RdBu_r"):
    """Несколько базисных функций окрестности крупной вершины.

    ``space`` — :class:`eem.gmsfem.multiscale.CoarseSpace`; столбцы
    ``vertex*max_modes + j`` — моды ``j`` этой вершины. ``circle=(x, y, r)``
    отмечает центр окрестности.
    """
    vertices = (space.n_coarse + 1) ** 2
    if not 0 <= int(vertex) < vertices:
        raise ValueError("Номер крупной вершины вне крупной сетки")
    count = min(int(modes), space.max_modes)
    # Окрестность вершины — не более двух крупных ячеек в каждую сторону.
    height = 4.0 / space.n_coarse
    iy, ix = divmod(int(vertex), space.n_coarse + 1)
    x0, y0 = -2.0 + ix * height, -2.0 + iy * height
    extent = (max(-2.05, x0 - 1.05 * height), min(2.05, x0 + 1.05 * height),
              max(-2.05, y0 - 1.05 * height), min(2.05, y0 + 1.05 * height))
    plt = _pyplot()
    rows = int(np.ceil(count / 2))
    figure, axes = plt.subplots(rows, 2, figsize=(panel_size[0] * 2, panel_size[1] * rows),
                                squeeze=False, layout="constrained")
    columns = np.asarray(space.P[:, int(vertex) * space.max_modes + np.arange(count)].todense())
    artist = None
    for index in range(count):
        ax = axes.flat[index]
        amplitude = float(np.max(np.abs(columns[:, index]))) or 1.0
        data = FIELD_PARTS[part](columns[:, index]) / amplitude
        artist = ax.tricontourf(triangulation(mesh), data, levels=40, cmap=cmap,
                                vmin=-1, vmax=1)
        _finish(ax, title=f"вершина {vertex}, мода {index + 1}", extent=extent)
        if circle is not None:
            ax.plot(circle[0], circle[1], "k+", ms=10)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    if artist is not None:
        figure.colorbar(artist, ax=axes.ravel().tolist(), shrink=0.6, label=part)
    return figure


def plot_spectrum(space, vertices=None, *, ax=None, figsize=(6.0, 4.0), top: int = 12,
                  count: int | None = None):
    """Первые собственные значения локальных спектральных задач."""
    values = np.asarray(space.eigenvalues)
    selected = np.arange(len(values)) if vertices is None else np.atleast_1d(np.asarray(vertices))
    figure, ax = _new_axes(ax, figsize)
    shown = int(count or min(top, values.shape[1]))
    for vertex in selected[:top]:
        ax.semilogy(np.arange(1, shown + 1), np.maximum(values[vertex, :shown], 1e-16),
                    marker="o", ms=3, lw=1, alpha=0.7, label=f"вершина {vertex}")
    ax.set_xlabel("номер моды")
    ax.set_ylabel("собственное значение")
    ax.set_title(r"Локальный спектр ($\Psi^T K \Psi$, $\Psi^T S_\alpha \Psi$)")
    ax.grid(True, which="both", alpha=0.3)
    if len(selected) <= 5:
        ax.legend(fontsize=8)
    return figure


def plot_convergence(modes, errors, *, ax=None, figsize=(6.0, 4.0),
                     reference: float | None = None, label: str = "GMsFEM"):
    """Ошибка относительно мелкого решения в зависимости от числа мод."""
    modes = np.atleast_1d(np.asarray(modes, dtype=float))
    errors = np.atleast_1d(np.asarray(errors, dtype=float))
    if modes.shape != errors.shape:
        raise ValueError("modes и errors должны быть одной длины")
    figure, ax = _new_axes(ax, figsize)
    ax.semilogy(modes, errors, marker="o", label=label)
    if reference is not None:
        ax.axhline(float(reference), color="0.4", ls="--", lw=1, label="эталон")
    ax.set_xlabel("число мод на окрестность M")
    ax.set_ylabel("относительная L2-ошибка")
    ax.set_title("Сходимость многомасштабного решения")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return figure


def save_figure(figure, path, *, dpi: int = 160):
    """Сохранить фигуру в файл; каталог создаётся автоматически."""
    from pathlib import Path
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
