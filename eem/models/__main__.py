"""CLI: ``python3 -m eem.models {train,predict,evaluate}``.

    python3 -m eem.models train  --dataset data/scattering_k0_20 --output data/runs/sno_k0_20
    python3 -m eem.models predict --run data/runs/sno_k0_20 --k 0:20:21
    python3 -m eem.models evaluate --run data/runs/sno_k0_20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..datasets import load_dataset
from .emd import OperatorConfig, PODOperator

DEFAULT_DATA = Path("data/scattering_k0_20")
DEFAULT_RUN = Path("data/runs/sno_k0_20")


def parse_values(spec: str) -> np.ndarray:
    """``1.5`` | ``1.2,1.5`` | ``0:20:21`` (start:stop:count) → массив."""
    spec = spec.strip()
    if ":" in spec:
        start, stop, count = (float(part) for part in spec.split(":"))
        return np.linspace(start, stop, int(count))
    return np.asarray([float(part) for part in spec.split(",")])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m eem.models",
                                     description="POD + SNO: обучение и инференс")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="обучить и сохранить оператор")
    train.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    train.add_argument("--output", type=Path, default=DEFAULT_RUN)
    train.add_argument("--rank", type=int, default=24)
    train.add_argument("--width", type=int, default=64)
    train.add_argument("--depth", type=int, default=4)
    train.add_argument("--modes", type=int, default=None, dest="spectral_modes",
                       help="усечение спектрального слоя (по умолчанию modes = rank)")
    train.add_argument("--basis", choices=("chebyshev", "fourier"), default="chebyshev")
    train.add_argument("--spatial-basis", choices=("pod", "svd"), default="pod",
                       help="pod: комплексный POD; svd: раздельные базисы Re/Im")
    train.add_argument("--rank-imag", type=int, default=None,
                       help="число мод мнимой части (только для --spatial-basis svd)")
    train.add_argument("--no-center", action="store_true",
                       help="не вычитать среднее (чистый SVD)")
    train.add_argument("--architecture", choices=("sno", "multiscale"), default="sno",
                       help="sno: encoder-model-decoder; multiscale: многомасштабные ветви")
    train.add_argument("--branches", type=int, default=8,
                       help="число ветвей для --architecture multiscale")
    train.add_argument("--scales", default=None,
                       help="начальные масштабы ветвей через запятую")
    train.add_argument("--activation", choices=("sine", "gelu"), default="gelu",
                       help="активация ветвей multiscale SNO")
    train.add_argument("--material-rank", type=int, default=0)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--patience", type=int, default=40)
    train.add_argument("--learning-rate", type=float, default=5e-3)
    train.add_argument("--seed", type=int, default=2026)
    train.add_argument("--quiet", action="store_true")

    predict = sub.add_parser("predict", help="инференс без FEM: поля u_s по (k, θ)")
    predict.add_argument("--run", type=Path, default=DEFAULT_RUN)
    predict.add_argument("--dataset", type=Path, default=None,
                         help="взять запросы из датасета вместо --k/--theta")
    predict.add_argument("--split", default="test")
    predict.add_argument("--indices", type=int, nargs="+", default=None)
    predict.add_argument("--k", default=None, help="1.0 | 1.0,1.5 | 0:20:21")
    predict.add_argument("--theta", default=None, help="то же; по умолчанию 8 направлений")
    predict.add_argument("--output", type=Path, default=None)

    evaluate = sub.add_parser("evaluate", help="оценить сохранённый оператор")
    evaluate.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    evaluate.add_argument("--run", type=Path, default=DEFAULT_RUN)
    evaluate.add_argument("--split", nargs="+", default=("train", "validation", "test"))
    return parser


def _summary(result: dict) -> dict:
    return {key: result[key] for key in ("samples", "mean", "median", "p95", "max")}


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "train":
        dataset = load_dataset(args.dataset)
        scales = (tuple(float(value) for value in args.scales.split(","))
                  if args.scales else None)
        config = OperatorConfig(rank=args.rank, width=args.width, depth=args.depth,
                                spectral_modes=args.spectral_modes, basis=args.basis,
                                spatial_basis=args.spatial_basis, rank_imag=args.rank_imag,
                                center=not args.no_center,
                                architecture=args.architecture, branches=args.branches,
                                scales=scales, activation=args.activation,
                                material_rank=args.material_rank, epochs=args.epochs,
                                batch_size=args.batch_size, patience=args.patience,
                                learning_rate=args.learning_rate, seed=args.seed)
        operator = PODOperator.fit(dataset, config, progress=None if args.quiet else print)
        operator.save(args.output)
        report = {"config": operator.config.to_dict(), "best": operator.best,
                  "splits": {split: _summary(operator.evaluate(dataset, split))
                             for split in ("train", "validation", "test")}}
        for split, summary in report["splits"].items():
            print(f"{split:11s}: mean {summary['mean']:.3%}  p95 {summary['p95']:.3%}")
        (args.output / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"оператор сохранён: {args.output}")
        return 0

    operator = PODOperator.load(args.run)
    if args.command == "evaluate":
        dataset = load_dataset(args.dataset)
        for split in args.split:
            print(f"{split:11s}: mean {_summary(operator.evaluate(dataset, split))['mean']:.3%}")
        return 0

    if args.k is not None:
        ks, thetas = parse_values(args.k), parse_values(args.theta or "0:6.283185307179586:8")
        k0, theta = (array.reshape(-1) for array in
                     np.meshgrid(ks, thetas, indexing="ij"))
        fields = operator.predict(k0, theta)
    elif args.dataset is not None:
        dataset = load_dataset(args.dataset)
        indices = (np.atleast_1d(args.indices) if args.indices is not None
                   else dataset.split_indices()[("train", "validation", "test").index(args.split)])
        k0, theta = np.asarray(dataset.k0)[indices], np.asarray(dataset.theta)[indices]
        fields = operator.predict_dataset(dataset, indices)
    else:
        raise SystemExit("нужен либо --k/--theta, либо --dataset")
    output = args.output or args.run / "predictions.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, k=k0.astype(np.float64), theta=theta.astype(np.float64),
                        u_scat=np.asarray(fields, dtype=np.complex128),
                        rank=np.asarray(operator.basis.rank))
    print(json.dumps({"output": str(output), "samples": int(len(k0)),
                      "nodes": int(fields.shape[-1]), "max_abs": float(np.abs(fields).max())},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
