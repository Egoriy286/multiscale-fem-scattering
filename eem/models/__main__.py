"""CLI обучения оператора: ``python3 -m eem.models {train,evaluate,describe}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..datasets import load_dataset
from ..utils.runtime import describe_runtime
from .emd import OperatorConfig, PODOperator

DEFAULT_DATA = "data/scattering_100x8"
DEFAULT_RUN = "data/runs/sno"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m eem.models",
                                     description="POD + SNO (encoder→model→decoder): "
                                                 "обучение и оценка")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="обучить и сохранить оператор")
    train.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATA))
    train.add_argument("--output", type=Path, default=Path(DEFAULT_RUN))
    train.add_argument("--rank", type=int, default=24)
    train.add_argument("--width", type=int, default=64)
    train.add_argument("--depth", type=int, default=4)
    train.add_argument("--modes", type=int, default=None, dest="spectral_modes",
                       help="число усечённых мод спектрального слоя (по умолчанию — без усечения)")
    train.add_argument("--basis", choices=("chebyshev", "fourier"), default="chebyshev")
    train.add_argument("--material-rank", type=int, default=0)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--patience", type=int, default=40)
    train.add_argument("--learning-rate", type=float, default=5e-3)
    train.add_argument("--weight-decay", type=float, default=1e-5)
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--device", default="auto")
    train.add_argument("--quiet", action="store_true")

    evaluate = subparsers.add_parser("evaluate", help="оценить сохранённый оператор")
    evaluate.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATA))
    evaluate.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    evaluate.add_argument("--split", nargs="+", default=("train", "validation", "test"))
    evaluate.add_argument("--json", type=Path, default=None)

    predict = subparsers.add_parser("predict", help="инференс без FEM: поля u_s по (k, θ)")
    predict.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    predict.add_argument("--dataset", type=Path, default=None,
                         help="взять запросы из датасета (k, θ по строкам)")
    predict.add_argument("--split", default="test")
    predict.add_argument("--indices", type=int, nargs="+", default=None)
    predict.add_argument("--k", default=None,
                         help="1.0 | 1.0,1.5 | 1.0:2.0:11 (start:stop:count)")
    predict.add_argument("--theta", default=None,
                         help="то же; по умолчанию 8 направлений в [0, 2π)")
    predict.add_argument("--output", type=Path, default=None)
    predict.add_argument("--device", default="auto")

    describe = subparsers.add_parser("describe", help="архитектура и параметры запуска")
    describe.add_argument("--run", type=Path, default=Path(DEFAULT_RUN))
    return parser


def parse_values(spec: str) -> np.ndarray:
    """``1.0`` | ``1.0,1.5`` | ``1.0:2.0:11`` (start:stop:count) → массив."""
    spec = spec.strip()
    if ":" in spec:
        start, stop, count = (float(part) for part in spec.split(":"))
        return np.linspace(start, stop, int(count))
    if "," in spec:
        return np.asarray([float(part) for part in spec.split(",")], dtype=np.float64)
    return np.atleast_1d(float(spec))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        dataset = load_dataset(args.dataset)
        config = OperatorConfig(rank=args.rank, width=args.width, depth=args.depth,
                                spectral_modes=args.spectral_modes, basis=args.basis,
                                material_rank=args.material_rank, epochs=args.epochs,
                                batch_size=args.batch_size, patience=args.patience,
                                learning_rate=args.learning_rate,
                                weight_decay=args.weight_decay, seed=args.seed,
                                device=args.device)
        print(json.dumps({"runtime": describe_runtime()}, ensure_ascii=False))
        operator = PODOperator.fit(dataset, config,
                                   progress=None if args.quiet else print)
        operator.save(args.output)
        report = operator.describe()
        for split in ("train", "validation", "test"):
            result = operator.evaluate(dataset, split)
            report.setdefault("splits", {})[split] = {
                key: result[key] for key in ("samples", "mean", "median", "p95", "max")}
            print(f"{split:11s}: mean {result['mean']:.3%}  median {result['median']:.3%}  "
                  f"p95 {result['p95']:.3%}  max {result['max']:.3%}")
        (args.output / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Оператор сохранён: {args.output}")
        return 0
    if args.command == "evaluate":
        dataset = load_dataset(args.dataset)
        operator = PODOperator.load(args.run)
        summary = {}
        for split in args.split:
            result = operator.evaluate(dataset, split)
            summary[split] = {key: result[key] for key in ("samples", "mean", "median", "p95", "max")}
            print(f"{split:11s}: mean {result['mean']:.3%}  max {result['max']:.3%}")
        if args.json:
            args.json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        return 0
    if args.command == "predict":
        operator = PODOperator.load(args.run, device=args.device)
        if args.k is not None:
            ks = parse_values(args.k)
            thetas = parse_values(args.theta) if args.theta else np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
            fields = operator.predict_grid(ks, thetas)
            k_grid, theta_grid = np.meshgrid(ks, thetas, indexing="ij")
            k0, theta = k_grid.reshape(-1), theta_grid.reshape(-1)
            fields = fields.reshape(-1, fields.shape[-1])
        elif args.dataset is not None:
            dataset = load_dataset(args.dataset)
            indices = (np.atleast_1d(args.indices) if args.indices is not None
                       else dataset.split_indices(args.split))
            k0 = np.asarray(dataset.k0)[indices]
            theta = np.asarray(dataset.theta)[indices]
            fields = operator.predict_dataset(dataset, indices)
        else:
            raise SystemExit("нужен либо --k/--theta, либо --dataset")
        output = args.output or args.run / "predictions.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, k=k0.astype(np.float64), theta=theta.astype(np.float64),
                            u_scat=fields.astype(np.complex128),
                            rank=np.asarray(operator.basis.rank),
                            pod_truncation=np.asarray(operator.basis.truncation_error()))
        magnitude = np.abs(fields)
        print(json.dumps({"run": str(args.run), "output": str(output),
                          "samples": int(len(k0)), "nodes": int(fields.shape[-1]),
                          "rank": int(operator.basis.rank),
                          "pod_truncation": float(operator.basis.truncation_error()),
                          "mean_abs": float(magnitude.mean()),
                          "max_abs": float(magnitude.max())}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "describe":
        print(json.dumps(PODOperator.load(args.run).describe(), indent=2, ensure_ascii=False))
        return 0
    raise ValueError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
