"""Encoder → Model → Decoder: POD-энкодер, SNO-модель, POD-декодер.

Конвейер (см. ``eem/architecture.md``)::

    (k, θ, материал) ──Encoder──▶ токены (L, C) ──SNO──▶ токены (L, 2)
        ──Decoder──▶ коэффициенты POD c ∈ ℂ^r ──POD-декодер──▶ u_s на сетке

* **Encoder** — обучаемый ``Linear`` над признаками запроса (масштабированная
  частота, направление, POD-коэффициенты материала), разложенными по ``L``
  модам: он превращает вектор признаков в последовательность токенов.
* **Model** — :class:`eem.sno.SpectralNeuralOperator`: стек спектральных
  блоков, диагональных в базисе Чебышёва/Фурье по оси коэффициентов.
* **Decoder** — обучаемый ``Linear`` из скрытого канала в ``(Re, Im)``
  коэффициентов POD; аналитический POD-декодер ``mean + Φc`` восстанавливает
  поле на сетке.

POD-базис ортонормирован в массе ``M``, поэтому относительная L2-ошибка поля
равна ``sqrt(‖c − ĉ‖² + ‖r‖²)/‖u‖``: обучение идёт в пространстве
коэффициентов, без обхода сетки и без FEM в цикле.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import torch
from torch import nn

from ..pod import PODBasis, SVDBasis, load_basis
from ..sno.spectral import SpectralNeuralOperator
from ..sno.multiscale import DEFAULT_SCALES, MultiscaleSNO
from ..utils.core import write_json
from ..utils.metrics import mass_norm2, relative_l2
from ..utils.core import pick_device
from ..utils.core import set_seed

__all__ = ["OperatorGeometry", "load_geometry", "OperatorConfig", "Encoder", "Decoder",
           "EncoderModelDecoder", "PODOperator", "train_operator", "relative_loss"]

Progress = Callable[[str], None] | None
SPLIT_NAMES = {"train": 0, "validation": 1, "test": 2}

GEOMETRY_KEYS = ("dof_coords", "triangles", "etal_circles")


@dataclass
class OperatorGeometry:
    """Узлы и треугольники P1-сетки, сохранённые рядом с оператором.

    Нужна только для рисунков: сами предсказания считаются на узлах и без
    геометрии, поэтому ``eem.models`` не зависит от ``eem.fem``.
    """

    coordinates: np.ndarray
    triangles: np.ndarray
    circles: np.ndarray | None = None

    @property
    def nodes(self) -> int:
        return int(len(self.coordinates))


def load_geometry(path: str | Path) -> OperatorGeometry | None:
    """Прочитать ``geometry.npz`` из каталога запуска или датасета."""
    file = Path(path).expanduser()
    file = file if file.suffix == ".npz" else file / "geometry.npz"
    if not file.exists():
        return None
    with np.load(file, allow_pickle=False) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    return OperatorGeometry(coordinates=payload["dof_coords"], triangles=payload["triangles"],
                            circles=payload.get("etal_circles"))


@dataclass(frozen=True)
class OperatorConfig:
    """Гиперпараметры оператора; всё, что нужно для воспроизведения."""

    rank: int = 24
    width: int = 64
    depth: int = 4
    spectral_modes: int | None = None      # None → без усечения (равно rank)
    spatial_basis: str = "pod"             # "pod" | "svd" (Re/Im раздельно)
    rank_imag: int | None = None           # только для svd; None → = rank
    center: bool = True                    # svd: центрировать компоненты
    basis: str = "chebyshev"
    architecture: str = "sno"              # "sno" | "multiscale"
    branches: int = 8                      # multiscale: число ветвей
    scales: tuple[float, ...] | None = None  # multiscale: начальные масштабы входа
    activation: str = "gelu"               # multiscale: sine | gelu
    material_rank: int = 0
    learning_rate: float = 5e-3
    weight_decay: float = 1e-5
    epochs: int = 200
    batch_size: int = 32
    patience: int = 40
    seed: int = 2026
    device: str = "auto"

    def validate(self) -> "OperatorConfig":
        for name in ("rank", "width", "depth", "epochs", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} должно быть целым >= 1")
        if self.material_rank < 0:
            raise ValueError("material_rank должен быть >= 0")
        if self.basis not in ("chebyshev", "fourier"):
            raise ValueError("basis должен быть 'chebyshev' или 'fourier'")
        if self.spatial_basis not in ("pod", "svd"):
            raise ValueError("spatial_basis должен быть 'pod' или 'svd'")
        if self.architecture not in ("sno", "multiscale"):
            raise ValueError("architecture должен быть 'sno' или 'multiscale'")
        if isinstance(self.branches, bool) or not isinstance(self.branches, int) \
                or self.branches < 1:
            raise ValueError("branches должно быть целым >= 1")
        if self.activation not in ("sine", "gelu"):
            raise ValueError("activation должен быть 'sine' или 'gelu'")
        scales = self.scales
        if scales is None and self.architecture == "multiscale":
            if self.branches != len(DEFAULT_SCALES):
                raise ValueError("Для другого числа ветвей задайте scales явно")
            scales = DEFAULT_SCALES
        if scales is not None:
            try:
                scales = tuple(float(value) for value in scales)
            except (TypeError, ValueError):
                raise ValueError("scales должен быть последовательностью чисел") from None
            if len(scales) != self.branches or not all(
                    math.isfinite(value) and value > 0 for value in scales):
                raise ValueError("scales: нужно branches конечных положительных значений")
        if self.rank_imag is not None:
            if isinstance(self.rank_imag, bool) or not isinstance(self.rank_imag, int) \
                    or self.rank_imag < 1:
                raise ValueError("rank_imag должен быть целым >= 1 или None")
        if not self.learning_rate > 0:
            raise ValueError("learning_rate должен быть положительным")
        if self.patience < 1:
            raise ValueError("patience должен быть >= 1")
        modes = self.spectral_modes
        if modes is None:
            # По умолчанию свёртка не усекается: индекс POD-моды не имеет
            # физического порядка «частоты», и усечение по нему теряет
            # информативные смешивания (см. eem/architecture.md, §4).
            return replace(self, spectral_modes=max(self.rank, self.material_rank, 1),
                           scales=scales)
        if isinstance(modes, bool) or not isinstance(modes, int) or modes < 1:
            raise ValueError("spectral_modes должен быть целым >= 1 или None")
        return replace(self, scales=scales)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Encoder → Model → Decoder
# --------------------------------------------------------------------------
class Encoder(nn.Module):
    """Признаки запроса → последовательность токенов ``(batch, length, token_dim)``.

    Токен ``j``: ``[k̂, cos θ, sin θ, m_j]``, где ``m_j`` — ``j``-й
    POD-коэффициент материала (канал есть только при ``material_rank > 0``).
    Все токены несут одни и те же параметры волны: позиция токена — номер
    моды POD, поэтому ось последовательности для SNO осмысленна.
    """

    def __init__(self, token_dim: int, length: int, material_rank: int = 0):
        super().__init__()
        self.token_dim = int(token_dim)
        self.length = int(length)
        self.material_rank = int(material_rank)
        self.lift = nn.Linear(self.token_dim, self.token_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("features должен быть (batch, features)")
        batch = features.shape[0]
        tokens = features.new_zeros((batch, self.length, self.token_dim))
        tokens[:, :, :3] = features[:, :3].unsqueeze(1)
        if self.material_rank:
            material = features[:, 3:3 + self.material_rank]
            take = min(material.shape[1], self.length)
            tokens[:, :take, 3] = material[:, :take]
        return self.lift(tokens)


class Decoder(nn.Module):
    """Токены ``(batch, length, 2)`` → комплексные коэффициенты ``(batch, rank, 2)``."""

    def __init__(self, rank: int):
        super().__init__()
        self.rank = int(rank)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens[:, :self.rank]


class EncoderModelDecoder(nn.Module):
    """Полная обучаемая сборка ``Encoder → SNO → Decoder``.

    Вход — признаки запроса, выход — ``(Re, Im)`` коэффициентов POD. Само поле
    восстанавливает :class:`PODOperator` через POD-декодер.
    """

    def __init__(self, token_dim: int, length: int, config: OperatorConfig):
        super().__init__()
        self.config = config
        self.length = int(length)
        self.token_dim = int(token_dim)
        self.encoder = Encoder(token_dim, length, config.material_rank)
        self.model = SpectralNeuralOperator(token_dim, length, width=config.width,
                                            depth=config.depth,
                                            modes=config.spectral_modes,
                                            basis=config.basis)
        self.decoder = Decoder(config.rank)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.model(self.encoder(features)))

    def describe(self) -> dict:
        report = self.model.describe()
        report["encoder_features"] = int(self.token_dim)
        report["parameters"] = int(sum(p.numel() for p in self.parameters()))
        report["trainable_parameters"] = int(sum(p.numel() for p in self.parameters()
                                                 if p.requires_grad))
        return report


def _build_network(config: OperatorConfig, token_dim: int, feature_dim: int,
                   length: int) -> nn.Module:
    """Сеть по конфигурации: прежний EMD или многомасштабный коэффициентный SNO."""
    if config.architecture == "multiscale":
        return MultiscaleSNO(feature_dim, config.rank, width=config.width, depth=config.depth,
                             branches=config.branches, scales=config.scales,
                             activation=config.activation)
    return EncoderModelDecoder(token_dim, length, config)


# --------------------------------------------------------------------------
# Оператор целиком: POD-энкодер + EMD + POD-декодер
# --------------------------------------------------------------------------
@dataclass
class PODOperator:
    """Обученный конвейер «POD-энкодер → SNO → POD-декодер».

    ``basis`` — POD рассеянного поля, ``material_basis`` — POD коэффициентов
    среды (для переменных сред). Модель обучается по train, эпоха выбирается
    по validation; метрика — та же относительная L2-ошибка поля, что в
    :mod:`eem.utils.metrics`.
    """

    config: OperatorConfig
    basis: PODBasis
    network: EncoderModelDecoder
    normalizer: dict
    material_basis: PODBasis | None = None
    history: list = field(default_factory=list)
    dataset_info: dict = field(default_factory=dict)
    best: dict = field(default_factory=dict)
    run_directory: Path | None = None

    # -- признаки ----------------------------------------------------------
    @property
    def token_dim(self) -> int:
        return 3 + (1 if self.config.material_rank else 0)

    @property
    def length(self) -> int:
        return max(self.config.rank, self.config.material_rank)

    @property
    def feature_dim(self) -> int:
        """Длина вектора признаков запроса (см. :meth:`_scaled`)."""
        return 3 + self.config.material_rank

    def _scaled(self, k, theta, material=None) -> np.ndarray:
        k = np.atleast_1d(np.asarray(k, dtype=np.float64)).reshape(-1)
        theta = np.atleast_1d(np.asarray(theta, dtype=np.float64)).reshape(-1)
        if len(theta) == 1 and len(k) > 1:
            theta = np.repeat(theta, len(k))
        if not (np.all(np.isfinite(k)) and np.all(np.isfinite(theta))):
            raise ValueError("k and theta must be finite")
        if np.any((k < 0) | (k > 20)):
            raise ValueError("k must be in [0, 20]")
        if len(k) != len(theta):
            raise ValueError("k и theta должны иметь одинаковую длину")
        columns = [((k - self.normalizer["k_mean"]) / self.normalizer["k_std"]).reshape(-1, 1),
                   np.cos(theta).reshape(-1, 1), np.sin(theta).reshape(-1, 1)]
        if self.config.material_rank:
            if material is None:
                raise ValueError("Для material_rank > 0 нужны коэффициенты материала")
            encoded = np.real(self.material_basis.encode(np.atleast_2d(
                np.asarray(material, dtype=np.float64))))
            encoded = (encoded - self.normalizer["m_mean"]) / self.normalizer["m_std"]
            padded = np.zeros((len(k), self.config.material_rank))
            take = min(encoded.shape[1], self.config.material_rank)
            padded[:, :take] = encoded[:, :take]
            columns.append(padded)
        return np.concatenate(columns, axis=1)

    # -- обучение ----------------------------------------------------------
    @classmethod
    def fit(cls, dataset, config: OperatorConfig | None = None, *,
            train: str | int = "train", validation: str | int = "validation",
            progress: Progress = print, basis: PODBasis | None = None) -> "PODOperator":
        """Обучить оператор на датасете :mod:`eem.datasets`."""
        config = (config or OperatorConfig()).validate()
        set_seed(config.seed)
        device = pick_device(config.device)
        train_indices, validation_indices = _split(dataset, train), _split(dataset, validation)
        if not len(train_indices) or not len(validation_indices):
            raise ValueError("Нужны непустые train и validation")
        started = perf_counter()
        fields = np.asarray(dataset.u_scat)[train_indices]
        if basis is None:
            basis = _fit_basis(config, fields, dataset.mass_matrix)
        elif basis.nodes != fields.shape[1]:
            raise ValueError("Готовый базис не согласован с сеткой датасета")
        length = int(getattr(basis, "length", basis.rank))
        if length != config.rank:
            # Фактический ранг базиса может быть меньше запрошенного (нулевые
            # моды); декодер и длина токенов совпадают именно с ним.
            config = replace(config, rank=length)
            if config.rank < 1:
                raise ValueError("базис не дал ни одной моды: проверьте снимки")
        normalizer: dict = {}
        material_basis = None
        if config.material_rank:
            material = np.asarray(dataset.alpha_cells)[train_indices]
            material_basis = PODBasis.fit(material, rank=config.material_rank,
                                          mass=None, seed=config.seed)
            encoded = np.real(material_basis.encode(material))
            normalizer["m_mean"] = encoded.mean(axis=0)
            normalizer["m_std"] = np.maximum(encoded.std(axis=0), 1e-8)
        k_train = np.asarray(dataset.k0)[train_indices]
        normalizer["k_mean"] = float(k_train.mean())
        normalizer["k_std"] = float(max(k_train.std(), 1e-8))
        if config.architecture == "multiscale":
            # Один скалярный масштаб выхода по train, как в multiscale SNO:
            # сеть учит нормированные коэффициенты, физическая ошибка
            # восстанавливается умножением на scale.
            target = basis.encode(fields)
            coefficient_scale = float(np.sqrt(np.mean(np.abs(target) ** 2)))
            if not np.isfinite(coefficient_scale) or coefficient_scale <= 0:
                raise ValueError("Не удалось вычислить масштаб target-коэффициентов")
            normalizer["coefficient_scale"] = coefficient_scale
        operator = cls(config=config, basis=basis, network=None, normalizer=normalizer,
                       material_basis=material_basis,
                       dataset_info=dict(directory=str(getattr(dataset, "directory", "")),
                                         samples=int(len(dataset)),
                                         train=int(len(train_indices)),
                                         validation=int(len(validation_indices)),
                                         split_strategy=getattr(dataset, "split_strategy", "frequency")))
        operator.network = _build_network(config, operator.token_dim, operator.feature_dim,
                                          operator.length).to(device)
        if progress:
            report = operator.network.describe()
            progress(f"POD rank {basis.rank}, энергия {basis.energy_ratio[-1]:.6f}, "
                     f"усечение {basis.truncation_error():.2e}; "
                     f"параметров {report['parameters']}; device={device}")
        batches = {"train": _prepare(operator, dataset, train_indices),
                   "validation": _prepare(operator, dataset, validation_indices)}
        operator.history, best_epoch, best_value = _train(operator.network, batches, config,
                                                          device, progress)
        operator.best = {"epoch": best_epoch, "validation": best_value,
                         "parameters": operator.network.describe()["parameters"]}
        operator.dataset_info.update(fit_seconds=perf_counter() - started, device=device,
                                     pod_rank=int(basis.rank), epochs=len(operator.history))
        return operator

    # -- предсказание ------------------------------------------------------
    def coefficients(self, k, theta, material=None) -> np.ndarray:
        """Комплексные POD-коэффициенты ``(n, rank)`` для запросов ``(k, θ)``."""
        features = self._scaled(k, theta, material)
        device = next(self.network.parameters()).device
        self.network.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(device)
            prediction = self.network(tensor).cpu().numpy()
        scale = float(self.normalizer.get("coefficient_scale", 1.0))
        return (prediction[..., 0] + 1j * prediction[..., 1]) * scale

    def predict(self, k, theta, material=None) -> np.ndarray:
        """Поля ``u_s`` на узлах сетки ``(n, nodes)``: ``mean + Φ c``."""
        fields = self.basis.decode(self.coefficients(k, theta, material))
        k = np.atleast_1d(np.asarray(k, dtype=np.float64)).reshape(-1)
        zero = k == 0
        if np.any(zero):
            fields[zero] = 0.0
        return fields

    __call__ = predict

    def predict_grid(self, k, theta, material=None) -> np.ndarray:
        """Поля на декартовой сетке запросов: ``(len(k), len(theta), nodes)``."""
        ks = np.atleast_1d(np.asarray(k, dtype=np.float64)).reshape(-1)
        thetas = np.atleast_1d(np.asarray(theta, dtype=np.float64)).reshape(-1)
        fields = self.predict(np.repeat(ks, len(thetas)), np.tile(thetas, len(ks)), material)
        return fields.reshape(len(ks), len(thetas), -1)

    def predict_dataset(self, dataset, indices=None, *, block: int = 64) -> np.ndarray:
        """Предсказать поля для строк датасета батчами (без загрузки всех полей)."""
        indices = np.arange(len(dataset)) if indices is None else np.atleast_1d(indices)
        material = np.asarray(dataset.alpha_cells) if self.config.material_rank else None
        chunks = []
        for start in range(0, len(indices), block):
            selected = indices[start:start + block]
            chunks.append(self.predict(np.asarray(dataset.k0)[selected],
                                       np.asarray(dataset.theta)[selected],
                                       None if material is None else material[selected]))
        if not chunks:
            return np.empty((0, self.basis.nodes), dtype=np.complex128)
        return np.concatenate(chunks)

    # -- оценка ------------------------------------------------------------
    def evaluate(self, dataset, split: str | int = "test", *, indices=None) -> dict:
        """Относительная L2-ошибка поля (mean/median/p95/max) для split."""
        indices = np.atleast_1d(indices) if indices is not None else _split(dataset, split)
        prediction = self.predict_dataset(dataset, indices)
        truth = np.asarray(dataset.u_scat)[indices]
        errors = np.atleast_1d(relative_l2(dataset.mass_matrix, truth, prediction))
        return {"split": str(split), "samples": int(len(errors)),
                "mean": float(errors.mean()), "median": float(np.median(errors)),
                "p95": float(np.percentile(errors, 95)), "max": float(errors.max()),
                "errors": errors}

    def geometry(self, directory: str | Path | None = None) -> OperatorGeometry | None:
        """Геометрия для рисунков: узлы/треугольники из каталога запуска."""
        for candidate in (directory, getattr(self, "run_directory", None),
                          self.dataset_info.get("directory")):
            if candidate and (found := load_geometry(candidate)) is not None:
                return found
        return None

    def reconstruction_error(self, dataset, split: str | int = "train") -> float:
        """Ошибка одного POD-усечения (нижняя граница для сети) на split."""
        indices = _split(dataset, split)
        fields = np.asarray(dataset.u_scat)[indices]
        return float(np.max(self.basis.projection_error(fields)))

    def describe(self) -> dict:
        report = self.network.describe()
        report.update(config=self.config.to_dict(), pod_rank=int(self.basis.rank),
                      spatial_basis=str(self.config.spatial_basis),
                      basis_kind=type(self.basis).__name__, coefficient_length=int(self.basis.length),
                      pod_energy=float(self.basis.energy_ratio[-1]) if self.basis.rank else None,
                      pod_truncation=float(self.basis.truncation_error()),
                      orthogonality_defect=float(self.basis.orthogonal_defect()),
                      history_epochs=len(self.history), best=dict(self.best),
                      dataset_info=dict(self.dataset_info))
        if hasattr(self.network, "branch_diagnostics"):
            report["branch_diagnostics"] = self.network.branch_diagnostics()
        return report

    # -- хранение ----------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        """Сохранить каталог: ``model.pt`` (веса+конфиг), ``pod.npz``, ``operator.json``."""
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.run_directory = directory
        self.basis.save(directory / "pod.npz")
        if self.material_basis is not None:
            self.material_basis.save(directory / "material_pod.npz")
        torch.save({"state": self.network.state_dict(), "config": self.config.to_dict(),
                    "normalizer": {key: np.asarray(value).tolist()
                                   for key, value in self.normalizer.items()},
                    "dataset_info": self.dataset_info, "history": self.history,
                    "best": self.best}, directory / "model.pt")
        source = Path(str(self.dataset_info.get("directory", ""))) / "geometry.npz"
        if source.exists() and not (directory / "geometry.npz").exists():
            with np.load(source, allow_pickle=False) as data:
                np.savez_compressed(directory / "geometry.npz",
                                    **{key: np.asarray(data[key]) for key in data.files
                                       if key in GEOMETRY_KEYS})
        write_json(directory / "operator.json", self.describe())
        return directory

    def load_state(self, directory: str | Path, *, device: str = "auto") -> "PODOperator":
        """Загрузить веса в уже созданный объект (см. :meth:`load`)."""
        directory = Path(directory).expanduser()
        payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=False)
        self.history = payload.get("history", [])
        self.dataset_info = payload.get("dataset_info", {})
        self.best = payload.get("best", {})
        self.network.load_state_dict(payload["state"])
        self.network.to(pick_device(device)).eval()
        self.run_directory = directory
        return self

    @classmethod
    def load(cls, directory: str | Path, *, device: str = "auto") -> "PODOperator":
        """Прочитать сохранённый оператор (POD, конфиг, веса)."""
        directory = Path(directory).expanduser()
        payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=False)
        config = OperatorConfig(**payload["config"]).validate()
        operator = cls(config=config, basis=load_basis(directory / "pod.npz"), network=None,
                       normalizer={key: np.asarray(value, dtype=np.float64)
                                   for key, value in payload["normalizer"].items()},
                       material_basis=(PODBasis.load(directory / "material_pod.npz")
                                       if (directory / "material_pod.npz").exists() else None))
        operator.network = _build_network(config, operator.token_dim, operator.feature_dim,
                                          operator.length)
        return operator.load_state(directory, device=device)


def train_operator(dataset, **kwargs) -> PODOperator:
    """Короткая форма :meth:`PODOperator.fit`."""
    return PODOperator.fit(dataset, **kwargs)


# --------------------------------------------------------------------------
# Вспомогательные функции
# --------------------------------------------------------------------------
def _fit_basis(config: OperatorConfig, fields, mass) -> PODBasis | SVDBasis:
    """Пространственный базис: POD по комплексному полю или покомпонентный SVD."""
    if config.spatial_basis == "svd":
        return SVDBasis.fit(fields, rank=(config.rank, config.rank_imag or config.rank),
                            mass=mass, seed=config.seed, center=config.center)
    return PODBasis.fit(fields, rank=config.rank, mass=mass, seed=config.seed,
                        center=config.center)


def _split(dataset, split) -> np.ndarray:
    if isinstance(split, str):
        if split not in SPLIT_NAMES:
            raise ValueError(f"split должен быть одним из {tuple(SPLIT_NAMES)} или 0/1/2")
        split = SPLIT_NAMES[split]
    return dataset.split_indices()[int(split)]


def _prepare(operator: PODOperator, dataset, indices: np.ndarray) -> dict:
    """Тензоры признаков, целевых коэффициентов и энергетических слагаемых."""
    fields = np.asarray(dataset.u_scat)[indices]
    coefficients = operator.basis.encode(fields)
    scale = float(operator.normalizer.get("coefficient_scale", 1.0))
    norms = mass_norm2(dataset.mass_matrix, fields)
    # Точное тождество: ‖u − mean − Φc‖² = ‖u − mean‖² − ‖c‖² (базис M-ортонормирован).
    centred = mass_norm2(dataset.mass_matrix, fields - operator.basis.mean)
    residual = np.maximum(centred - np.sum(np.abs(coefficients) ** 2, axis=1), 0.0)
    if scale != 1.0:
        # Сеть предсказывает c/scale; множитель возвращает ту же физическую
        # ошибку: (scale²‖ĉ−c/scale‖² + ‖r‖²)/‖u‖².
        coefficients = coefficients / scale
        residual = residual / scale ** 2
        norms = norms / scale ** 2
    material = np.asarray(dataset.alpha_cells)[indices] if operator.config.material_rank else None
    features = operator._scaled(np.asarray(dataset.k0)[indices],
                                np.asarray(dataset.theta)[indices], material)
    return {
        "features": torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)),
        "coefficients": torch.from_numpy(np.ascontiguousarray(
            np.stack([coefficients.real, coefficients.imag], axis=-1), dtype=np.float32)),
        "residual": torch.from_numpy(residual.astype(np.float64)),
        "norm": torch.from_numpy(norms.astype(np.float64)),
    }


def relative_loss(error: torch.Tensor, residual: torch.Tensor, norm: torch.Tensor,
                  epsilon: float = 1e-24) -> torch.Tensor:
    """``mean sqrt((‖c − ĉ‖² + ‖r‖²) / ‖u‖²)`` с гладким поведением в нуле."""
    squared = (error + residual).clamp_min(0.0)
    numerator = squared / torch.sqrt(squared.clamp_min(epsilon))
    denominator = torch.sqrt(norm.clamp_min(epsilon))
    ratio = torch.where(norm > 0, numerator / denominator, torch.zeros_like(numerator))
    return ratio.mean()


def _train(network: nn.Module, batches: dict, config: OperatorConfig, device: str,
           progress: Progress) -> tuple[list, int, float]:
    """Цикл обучения: Adam + cosine, early stopping по validation.

    Возвращает историю, номер лучшей эпохи и лучшее значение validation.
    Лучшие веса восстанавливаются в сеть перед возвратом.
    """
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    train = {key: value.to(device) for key, value in batches["train"].items()}
    validation = {key: value.to(device) for key, value in batches["validation"].items()}
    generator = torch.Generator().manual_seed(config.seed)
    samples = len(train["features"])
    best_state, best_value, best_epoch, stale = None, float("inf"), -1, 0
    history: list[dict] = []
    for epoch in range(1, config.epochs + 1):
        network.train()
        order = torch.randperm(samples, generator=generator)
        total = 0.0
        for start in range(0, samples, config.batch_size):
            index = order[start:start + config.batch_size]
            prediction = network(train["features"][index])
            error = ((prediction - train["coefficients"][index]) ** 2).sum(dim=(1, 2))
            loss = relative_loss(error, train["residual"][index], train["norm"][index])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(index)
        scheduler.step()
        with torch.no_grad():
            network.eval()
            prediction = network(validation["features"])
            error = ((prediction - validation["coefficients"]) ** 2).sum(dim=(1, 2))
            validation_loss = float(relative_loss(error, validation["residual"],
                                                  validation["norm"]))
        history.append({"epoch": epoch, "train": total / max(samples, 1),
                        "validation": validation_loss,
                        "lr": float(optimizer.param_groups[0]["lr"])})
        if validation_loss < best_value - 1e-12:
            best_value, best_epoch, stale = validation_loss, epoch, 0
            best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
        else:
            stale += 1
        if progress and (epoch == 1 or epoch % max(1, config.epochs // 10) == 0):
            progress(f"эпоха {epoch:4d}: train {total / max(samples, 1):.4%}, "
                     f"validation {validation_loss:.4%}, lr {history[-1]['lr']:.2e}")
        if stale >= config.patience:
            if progress:
                progress(f"ранняя остановка на эпохе {epoch} (лучшая {best_epoch})")
            break
    if best_state is not None:
        network.load_state_dict(best_state)
    network.eval()
    return history, best_epoch, best_value
