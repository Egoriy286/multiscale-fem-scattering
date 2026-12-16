"""Обучение и оценка многомасштабного SNO на датасете ``eem``.

Запуск из корня репозитория::

    python3 eem/multiscale-sno/run.py
    python3 eem/multiscale-sno/run.py --activation sine --epochs 150
    python3 eem/multiscale-sno/run.py --quick

Оператор сохраняется в ``--output`` (``model.pt``, ``pod.npz``,
``operator.json``) вместе с ``metrics.json``. Обучение train-only: POD,
масштаб выхода и нормировки строятся только по train-части, эпоха
выбирается по validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eem.datasets import DatasetConfig, generate_dataset, load_dataset  # noqa: E402
from eem.models import OperatorConfig, PODOperator  # noqa: E402

DEFAULT_DATASET = ROOT / "data/scattering_100x8"
DEFAULT_OUTPUT = ROOT / "data/runs/multiscale_sno"


def _scales(text: str | None) -> tuple[float, ...] | None:
    if text is None:
        return None
    try:
        return tuple(float(value) for value in text.split(","))
    except ValueError:
        raise SystemExit("--scales: нужен список чисел через запятую") from None


def _quick_dataset(output: Path) -> Path:
    directory = output / "quick_dataset"
    if not (directory / "dataset_info.json").exists():
        generate_dataset(directory, DatasetConfig(
            k_range=(1.0, 2.0), n_frequencies=4, n_directions=2, h=0.1, n_coarse=20,
            quadrature_order=4, split_fractions=(0.5, 0.25, 0.25), seed=17,
            mesh_backend="gmsh"), progress=None)
    return directory


def _summary(operator: PODOperator, dataset) -> dict:
    details = ("samples", "mean", "median", "p95", "max")
    return {split: {key: operator.evaluate(dataset, split)[key] for key in details}
            for split in ("train", "validation", "test")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--scales", default=None,
                        help="начальные масштабы ветвей через запятую")
    parser.add_argument("--activation", choices=("sine", "gelu"), default="gelu")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--quick", action="store_true",
                        help="маленький синтетический датасет, 2 эпохи, rank 2")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    output = args.output.expanduser().resolve()
    if args.quick:
        dataset_path = _quick_dataset(output)
        epochs, rank, width, branches = 2, 2, 4, 2
        dataset = load_dataset(dataset_path)
    else:
        dataset_path = args.dataset.expanduser().resolve()
        dataset = load_dataset(dataset_path)
        epochs, rank, width, branches = args.epochs, args.rank, args.width, args.branches
    config = OperatorConfig(
        rank=rank, width=width, depth=args.depth, architecture="multiscale",
        branches=branches, scales=(1.0, 10.0) if args.quick else _scales(args.scales),
        activation=args.activation, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, epochs=epochs, batch_size=args.batch_size,
        patience=min(args.patience, epochs), seed=args.seed, device="cpu")
    operator = PODOperator.fit(dataset, config, progress=None if args.quiet else print)
    operator.save(output)
    report = {"dataset": str(dataset_path), **operator.describe(),
              "splits": _summary(operator, dataset)}
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"operator: {output}")
    for split in ("train", "validation", "test"):
        values = report["splits"][split]
        print(f"{split:11s} mean {values['mean']:.4%}  "
              f"median {values['median']:.4%}  p95 {values['p95']:.4%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
