"""Encoder → Model → Decoder: POD-энкодер, SNO-модель, POD-декодер.

    from eem.models import OperatorConfig, PODOperator
    from eem.datasets import load_dataset

    dataset = load_dataset("data/scattering_k0_20")
    operator = PODOperator.fit(dataset, OperatorConfig(rank=24, width=64, depth=4))
    print(operator.evaluate(dataset, "test")["mean"])
    operator.save("data/runs/sno_baseline")

Инференс — без датасета и без FEM::

    operator = PODOperator.load("data/runs/sno_baseline")
    field = operator(1.5, 0.7)                    # (n, nodes)
    grid = operator.predict_grid([1.2, 1.5], [0.0, 1.0])
    geometry = operator.geometry()                # узлы/треугольники для графиков

Сборка: :class:`Encoder` (признаки запроса → токены), :class:`EncoderModelDecoder`
(SNO-стек, :mod:`eem.sno`), :class:`Decoder` (токены → коэффициенты POD).
Пространственный базис — :class:`eem.pod.PODBasis` (комплексный POD) или
:class:`eem.pod.SVDBasis` (``OperatorConfig(spatial_basis="svd")``: раздельные
базисы ``Re u`` и ``Im u``, вариант SVD-SNO). Метрика обучения и оценки — та же
относительная L2-ошибка поля, что в :mod:`eem.utils.metrics`.
"""

from __future__ import annotations

from .emd import (Decoder, Encoder, EncoderModelDecoder, OperatorConfig, OperatorGeometry,
                  PODOperator, load_geometry, relative_loss, train_operator)

from .svd_sno import SVDSNOStudy, load_sample_study

__all__ = ["SVDSNOStudy", "load_sample_study", "Decoder", "Encoder", "EncoderModelDecoder", "OperatorConfig", "OperatorGeometry",
           "PODOperator", "load_geometry", "relative_loss", "train_operator"]
