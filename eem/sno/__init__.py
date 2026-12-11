"""SNO: спектральный нейрооператор над POD-коэффициентами.

    from eem.sno import SpectralNeuralOperator
    model = SpectralNeuralOperator(token_dim=4, length=24, width=64, depth=4,
                                   modes=12, basis="chebyshev")
    coefficients = model(tokens)      # (batch, 24, 2): Re и Im

Слой ``SpectralConv1d`` диагонален в базисе Чебышёва (или Фурье), поэтому
перемешивание коэффициентов глобальное, а параметров ``O(width²·modes)``.
Полный конвейер «POD-энкодер → SNO → POD-декодер» — в :mod:`eem.models`.
"""

from __future__ import annotations

from .spectral import BASES, SNOBlock, SpectralConv1d, SpectralNeuralOperator, chebyshev_matrices

__all__ = ["BASES", "SNOBlock", "SpectralConv1d", "SpectralNeuralOperator",
           "chebyshev_matrices"]
