"""Многомасштабный коэффициентный SNO: несколько масштабированных ветвей.

Сеть работает с вектором признаков запроса ``z`` и выдаёт нормированные
коэффициенты комплексного POD. В отличие от :mod:`eem.sno.spectral`, здесь
вход не разворачивается в последовательность токенов: каждая выходная мода
получает собственную строку уже на первом слое. Главная особенность —
``J`` независимых ветвей с обучаемыми масштабами входа:

    a_hat = sum_j gamma_j F_j(s_j z),

где ``F_j`` — плотный подъём ``z -> R x W``, ``D`` остаточных блоков
коэффициентного смешивания и линейная голова ``W -> 2`` (Re и Im).
Ветви обучаются совместно, а смешиваются только на выходе. Это
многомасштабный вариант из отчёта ``multiscale_sample_study``: те же
начальные масштабы ``(1, 40, 80, ..., 200)``, ``W=8`` и ``D=4``. В исходной
серии активация была ``sine``; в ``eem`` по умолчанию используется ``gelu``
как более устойчивая на датасете ``scattering_100x8``, а ``sine``
оставлена для совместимости.

Блок повторяет ``CoefficientBlock`` проекта:

    Z <- Z + D^{-1/2} sigma(Z W_loc + b + B Z W_ch),

где ``B`` смешивает строки (моды), а канальные матрицы общие для всех строк.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .spectral import _positive_int

__all__ = ["DEFAULT_SCALES", "MultiscaleBlock", "ScaledBranch", "MultiscaleSNO"]


DEFAULT_SCALES = (1.0, 40.0, 80.0, 100.0, 120.0, 140.0, 180.0, 200.0)
_ACTIVATIONS = {"sine": torch.sin, "gelu": F.gelu}


def _activation(name: str):
    if name not in _ACTIVATIONS:
        raise ValueError(f"activation должен быть одним из {tuple(_ACTIVATIONS)}")
    return _ACTIVATIONS[name]


def _scales(values: Iterable[float] | None, branches: int) -> tuple[float, ...]:
    if values is None:
        if branches != len(DEFAULT_SCALES):
            raise ValueError("Для другого числа ветвей задайте scales явно")
        return DEFAULT_SCALES
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        raise ValueError("scales должен быть последовательностью чисел") from None
    if len(result) != branches:
        raise ValueError(f"Нужно branches={branches} начальных масштабов")
    if not all(math.isfinite(value) and value > 0 for value in result):
        raise ValueError("scales должны быть конечными положительными числами")
    return result


class MultiscaleBlock(nn.Module):
    """Остаточный блок ``Z + D^{-1/2} sigma(Z W_loc + b + B Z W_ch)``."""

    def __init__(self, modes: int, width: int, depth: int, *, activation: str = "gelu"):
        super().__init__()
        self.output_modes = _positive_int(modes, "modes")
        self.width = _positive_int(width, "width")
        self.residual_scale = float(_positive_int(depth, "depth")) ** -0.5
        self.local = nn.Linear(self.width, self.width)
        self.channels = nn.Linear(self.width, self.width, bias=False)
        self.modes = nn.Linear(self.output_modes, self.output_modes, bias=False)
        self.activation = _activation(activation)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3 or values.shape[1:] != (self.output_modes, self.width):
            raise ValueError(f"Ожидался вход (batch, {self.output_modes}, {self.width})")
        mixed = self.modes(self.channels(values).transpose(-2, -1)).transpose(-2, -1)
        update = self.activation(self.local(values) + mixed)
        return values + self.residual_scale * update


class ScaledBranch(nn.Module):
    """Одна ветвь ``F_j``: масштаб подаётся входом снаружи.

    Хранение масштабов в :class:`MultiscaleSNO` (а не в ветви) сохраняет
    совместимость с оригинальными checkpoint'ами серии
    ``multiscale_sample_study``.
    """

    def __init__(self, input_dim: int, output_modes: int, width: int, depth: int,
                 *, activation: str = "gelu"):
        super().__init__()
        self.input_dim = _positive_int(input_dim, "input_dim")
        self.output_modes = _positive_int(output_modes, "output_modes")
        self.width = _positive_int(width, "width")
        self.depth = _positive_int(depth, "depth")
        self.lift = nn.Linear(self.input_dim, self.output_modes * self.width)
        self.blocks = nn.ModuleList(
            MultiscaleBlock(self.output_modes, self.width, self.depth, activation=activation)
            for _ in range(self.depth))
        self.project = nn.Linear(self.width, 2)
        self.activation = _activation(activation)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Ожидались признаки (batch, {self.input_dim})")
        hidden = self.activation(self.lift(features))
        hidden = hidden.reshape(len(features), self.output_modes, self.width)
        for block in self.blocks:
            hidden = block(hidden)
        return self.project(hidden)


class MultiscaleSNO(nn.Module):
    """Взвешенная сумма ``J`` независимых масштабированных ветвей.

    Вход — признаки ``(batch, input_dim)``, выход — ``(batch, output_modes, 2)``
    с вещественной и мнимой частями коэффициентов POD.
    """

    def __init__(self, input_dim: int, output_modes: int, *, width: int = 8, depth: int = 4,
                 branches: int = 8, scales: Iterable[float] | None = None,
                 activation: str = "gelu"):
        super().__init__()
        self.input_dim = _positive_int(input_dim, "input_dim")
        self.output_modes = _positive_int(output_modes, "output_modes")
        self.width = _positive_int(width, "width")
        self.depth = _positive_int(depth, "depth")
        self.branch_count = _positive_int(branches, "branches")
        self.activation_name = activation
        _activation(activation)
        self.initial_scales = _scales(scales, self.branch_count)
        self.scales = nn.Parameter(torch.tensor(self.initial_scales))
        self.branches = nn.ModuleList(
            ScaledBranch(self.input_dim, self.output_modes, self.width, self.depth,
                         activation=activation)
            for _ in range(self.branch_count))
        self.gamma = nn.Parameter(torch.full((self.branch_count,), 1.0 / self.branch_count))

    def branch_contributions(self, features: torch.Tensor) -> torch.Tensor:
        """Вклады ветвей ``γ_j F_j(s_j z)`` формы ``(batch, J, output_modes, 2)``."""
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Ожидались признаки (batch, {self.input_dim})")
        return torch.stack([weight * branch(scale * features)
                            for weight, scale, branch in zip(self.gamma, self.scales,
                                                              self.branches)], dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.branch_contributions(features).sum(dim=1)

    def branch_diagnostics(self) -> dict:
        """Текущие (обученные) масштабы ветвей и их веса."""
        return {"scales": [float(scale.detach()) for scale in self.scales],
                "gamma": [float(value) for value in self.gamma.detach()]}

    def describe(self) -> dict:
        parameters = sum(parameter.numel() for parameter in self.parameters())
        return {"architecture": "multiscale", "input_dim": self.input_dim,
                "length": self.output_modes, "output_modes": self.output_modes,
                "width": self.width, "depth": self.depth, "branches": self.branch_count,
                "activation": self.activation_name,
                "initial_scales": list(self.initial_scales),
                "parameters": int(parameters),
                "trainable_parameters": int(sum(parameter.numel()
                                                for parameter in self.parameters()
                                                if parameter.requires_grad))}
