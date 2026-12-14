"""Спектральные слои SNO в пространстве коэффициентов (PyTorch).

Модель работает с последовательностью POD-коэффициентов длины ``L``. Слой
:class:`SpectralConv1d` — свёртка, диагональная в базисе (Чебышёва или
Фурье): она умножает первые ``modes`` коэффициентов на обучаемые веса и
возвращает сигнал обратно. Это и есть SNO (спектральный нейрооператор):
глобальное перемешивание всех коэффициентов при ``O(L·modes)`` параметров
вместо ``O(L²)`` у плотной свёртки.

Стек оператора: ``Encoder → [SNOBlock]×depth → Decoder``; сами блоки живут
здесь, а сборка encoder-model-decoder — в :mod:`eem.models`.

Готовые библиотеки: ``torch`` (``torch.fft``, ``nn.Linear``, ``nn.GELU``);
матрица преобразования Чебышёва строится в NumPy на маленьком ``L×L``.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["SpectralConv1d", "SNOBlock", "SpectralNeuralOperator",
           "chebyshev_matrices", "BASES"]


BASES = ("chebyshev", "fourier")


def _positive_int(value, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} должно быть целым числом >= {minimum}")
    return int(value)


def chebyshev_matrices(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Матрица значений полиномов Чебышёва ``T[k, j] = T_k(x_j)`` и её обратная.

    Узлы — Чебышёв–Гаусс ``x_j = cos(π(j+½)/L)``; ``T`` обратима, поэтому
    прямое и обратное преобразования точные (не FFT-аппроксимация).
    """
    length = _positive_int(length, "length")
    nodes = np.cos(np.pi * (np.arange(length) + 0.5) / length)
    matrix = np.empty((length, length), dtype=np.float64)
    matrix[0] = 1.0
    if length > 1:
        matrix[1] = nodes
    for order in range(2, length):
        matrix[order] = 2 * nodes * matrix[order - 1] - matrix[order - 2]
    return matrix, np.linalg.inv(matrix)


class SpectralConv1d(nn.Module):
    """Спектральная свёртка по оси коэффициентов: ``x → B diag(w) B⁻¹ x``.

    Вход и выход — ``(batch, width, length)``. Обучаемых весов
    ``width² · modes``; высокие моды отбрасываются (низкочастотный фильтр).
    """

    def __init__(self, width: int, length: int, modes: int, *, basis: str = "chebyshev",
                 scale: float = 0.02):
        super().__init__()
        if basis not in BASES:
            raise ValueError(f"basis должен быть одним из {BASES}")
        self.width = _positive_int(width, "width")
        self.length = _positive_int(length, "length")
        # у rfft только length//2+1 частот: усечение ограничено ими
        available = self.length // 2 + 1 if basis == "fourier" else self.length
        self.modes = min(_positive_int(modes, "modes"), available)
        self.basis = basis
        if basis == "chebyshev":
            matrix, inverse = chebyshev_matrices(self.length)
            self.register_buffer("forward_matrix", torch.from_numpy(matrix).float())
            self.register_buffer("inverse_matrix", torch.from_numpy(inverse).float())
            self.weights = nn.Parameter(scale * torch.randn(self.width, self.width, self.modes))
        else:
            self.weights = nn.Parameter(scale * torch.randn(self.width, self.width, self.modes, 2))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3 or values.shape[1] != self.width or values.shape[2] != self.length:
            raise ValueError(f"Ожидался вход (batch, {self.width}, {self.length})")
        if self.basis == "chebyshev":
            coefficients = torch.einsum("lj,bcw->bcl", self.inverse_matrix, values)
            mixed = torch.zeros_like(coefficients)
            low = coefficients[:, :, :self.modes]
            mixed[:, :, :self.modes] = torch.einsum("icj,bcj->bij", self.weights, low)
            return torch.einsum("lj,bcj->bcl", self.forward_matrix, mixed)
        # ortho-нормировка: без неё irfft гасит ветвь в 1/L и слоты не смешиваются
        spectrum = torch.fft.rfft(values, dim=-1, norm="ortho")
        weights = torch.complex(self.weights[..., 0], self.weights[..., 1])
        mixed = torch.zeros_like(spectrum)
        mixed[:, :, :self.modes] = torch.einsum("icj,bcj->bij", weights,
                                                spectrum[:, :, :self.modes])
        return torch.fft.irfft(mixed, n=self.length, dim=-1, norm="ortho")


class SNOBlock(nn.Module):
    """``x + σ(W x + SpectralConv(x))`` — остаточный спектральный блок."""

    def __init__(self, width: int, length: int, modes: int, *, basis: str = "chebyshev",
                 activation: str = "gelu"):
        super().__init__()
        self.spectral = SpectralConv1d(width, length, modes, basis=basis)
        self.pointwise = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.activation = {"gelu": F.gelu, "relu": F.relu, "silu": F.silu}[activation]

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        mixed = self.pointwise(values.transpose(1, 2)).transpose(1, 2)
        return values + self.activation(self.norm((mixed + self.spectral(values)).transpose(1, 2))).transpose(1, 2)


class SpectralNeuralOperator(nn.Module):
    """Спектральный оператор над последовательностью токенов.

    Вход ``(batch, length, token_dim)`` — токены (коэффициенты материала и
    параметры волны), выход ``(batch, length, 2)`` — вещественная и мнимая
    части коэффициентов. ``length`` совпадает с числом выходных мод POD.
    """

    def __init__(self, token_dim: int, length: int, *, width: int = 64, depth: int = 4,
                 modes: int = 12, basis: str = "chebyshev", lift: str = "linear"):
        super().__init__()
        self.token_dim = _positive_int(token_dim, "token_dim")
        self.length = _positive_int(length, "length")
        self.width = _positive_int(width, "width")
        self.depth = _positive_int(depth, "depth")
        # эффективное число мод: у rfft частот вдвое меньше, чем отсчётов
        usable = self.length // 2 + 1 if basis == "fourier" else self.length
        self.modes = min(_positive_int(modes, "modes"), usable)
        self.basis = basis
        if lift not in ("linear", "shared"):
            raise ValueError("lift должен быть 'linear' или 'shared'")
        self.lift_kind = lift
        if lift == "linear":
            self.lift = nn.Linear(self.token_dim, self.width)
        else:  # один общий вес на все позиции токена, но с позиционным сдвигом
            self.lift = nn.Linear(self.token_dim, self.width)
            self.position = nn.Parameter(0.02 * torch.randn(1, self.length, self.width))
        self.blocks = nn.ModuleList(SNOBlock(self.width, self.length, self.modes, basis=basis)
                                    for _ in range(self.depth))
        self.project = nn.Linear(self.width, 2)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3 or tokens.shape[1] != self.length or tokens.shape[2] != self.token_dim:
            raise ValueError(f"Ожидались токены (batch, {self.length}, {self.token_dim})")
        hidden = self.lift(tokens)
        if self.lift_kind == "shared":
            hidden = hidden + self.position
        hidden = hidden.transpose(1, 2)          # (batch, width, length)
        for block in self.blocks:
            hidden = block(hidden)
        return self.project(hidden.transpose(1, 2))

    def describe(self) -> dict:
        """Сводка архитектуры для отчётов и ``architecture.md``."""
        parameters = sum(parameter.numel() for parameter in self.parameters())
        return {"token_dim": self.token_dim, "length": self.length, "width": self.width,
                "depth": self.depth, "modes": self.modes, "basis": self.basis,
                "lift": self.lift_kind, "parameters": int(parameters)}
