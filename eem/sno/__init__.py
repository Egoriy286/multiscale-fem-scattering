"""SNO: спектральный нейрооператор над POD-коэффициентами.

    from eem.sno import SpectralNeuralOperator
    model = SpectralNeuralOperator(token_dim=4, length=24, width=64, depth=4,
                                   modes=12, basis="chebyshev")
    coefficients = model(tokens)      # (batch, 24, 2): Re и Im

Слой ``SpectralConv1d`` диагонален в базисе Чебышёва (или Фурье), поэтому
перемешивание коэффициентов глобальное, а параметров ``O(width²·modes)``.
Полный конвейер «POD-энкодер → SNO → POD-декодер» — в :mod:`eem.models`.

Многомасштабный вариант :class:`MultiscaleSNO` (несколько ветвей с
обучаемыми масштабами входа, ``gelu``/``sine``, плотное смешивание мод)
даёт ``OperatorConfig(architecture="multiscale")``.
"""

from __future__ import annotations

from .spectral import BASES, SNOBlock, SpectralConv1d, SpectralNeuralOperator, chebyshev_matrices
from .multiscale import DEFAULT_SCALES, MultiscaleBlock, MultiscaleSNO, ScaledBranch

__all__ = ["BASES", "SNOBlock", "SpectralConv1d", "SpectralNeuralOperator",
           "chebyshev_matrices", "DEFAULT_SCALES", "MultiscaleBlock", "MultiscaleSNO",
           "ScaledBranch"]
