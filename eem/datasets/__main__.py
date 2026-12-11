"""CLI датасетов: ``python3 -m eem.datasets {plan,generate,inspect,multiscale}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_OUTPUT, DatasetConfig, load_config, plan_dataset


def _config_from_args(args, base: DatasetConfig | None = None) -> DatasetConfig:
    base = base or DatasetConfig()
    updated = dict(
        medium_mode=args.medium_mode if args.medium_mode else base.medium_mode,
        case=base.case if args.case is None else (None if args.case == "none" else args.case),
        n_frequencies=base.n_frequencies if args.n_frequencies is None else args.n_frequencies,
        n_directions=base.n_directions if args.n_directions is None else args.n_directions,
        k_range=base.k_range if args.k_range is None else tuple(args.k_range),
        h=base.h if args.h is None else args.h,
        n_coarse=base.n_coarse if args.n_coarse is None else args.n_coarse,
        seed=base.seed if args.seed is None else args.seed,
        fixed_medium_id=base.fixed_medium_id if args.fixed_medium_id is None else args.fixed_medium_id,
        active_range=base.active_range if args.active_range is None else tuple(args.active_range),
        alpha_range=base.alpha_range if args.alpha_range is None else tuple(args.alpha_range),
        n_range=base.n_range if args.n_range is None else tuple(args.n_range),
        split_fractions=base.split_fractions if args.split is None else tuple(args.split),
        reference_mesh=base.reference_mesh if args.reference_mesh is None else args.reference_mesh,
        quadrature_order=base.quadrature_order if args.quadrature_order is None else args.quadrature_order,
    )
    return DatasetConfig(**updated)


def _add_recipe_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT),
                        help=f"каталог датасета (по умолчанию {DEFAULT_OUTPUT})")
    parser.add_argument("--config", type=Path, default=None,
                        help="взять рецепт из готового config.json и применить переопределения")
    parser.add_argument("--medium-mode", choices=("static", "variable"), default=None)
    parser.add_argument("--case", default=None,
                        help="материал из eem.fem.MATERIALS ('none' — случайная среда)")
    parser.add_argument("--n-frequencies", type=int, default=None)
    parser.add_argument("--n-directions", type=int, default=None)
    parser.add_argument("--k-range", type=float, nargs=2, default=None)
    parser.add_argument("--h", type=float, default=None)
    parser.add_argument("--n-coarse", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fixed-medium-id", type=int, default=None)
    parser.add_argument("--active-range", type=int, nargs=2, default=None)
    parser.add_argument("--alpha-range", type=float, nargs=2, default=None)
    parser.add_argument("--n-range", type=float, nargs=2, default=None)
    parser.add_argument("--split", type=float, nargs=3, default=None)
    parser.add_argument("--reference-mesh", action=argparse.BooleanOptionalAction, default=None,
                        help="копировать эталонную сетку n=20, h=0.04 вместо генерации")
    parser.add_argument("--quadrature-order", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m eem.datasets",
        description="Генерация и проверка датасетов МКЭ-рассеяния (eem.fem).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="показать план без FEM и записи на диск")
    _add_recipe_options(plan)

    generate = subparsers.add_parser("generate", help="посчитать решения и записать датасет")
    _add_recipe_options(generate)
    generate.add_argument("--quiet", action="store_true")

    inspect = subparsers.add_parser("inspect", help="показать содержимое и контрольные суммы")
    inspect.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))

    multiscale = subparsers.add_parser("multiscale", help="крупные (GMsFEM) поля для готового датасета")
    multiscale.add_argument("--output", type=Path, default=Path(DEFAULT_OUTPUT))
    multiscale.add_argument("--n-coarse", type=int, default=10)
    multiscale.add_argument("--max-modes", type=int, default=16)
    multiscale.add_argument("--modes", type=int, default=None,
                            help="число мод в крупном пространстве (по умолчанию max-modes)")
    multiscale.add_argument("--basis-type", type=int, choices=(1, 2), default=2)
    multiscale.add_argument("--basis", choices=("spectral", "p1"), default="spectral")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        base = load_config(args.config) if args.config else None
        print(json.dumps(plan_dataset(_config_from_args(args, base)), indent=2, ensure_ascii=False))
        return 0
    if args.command == "inspect":
        from .loading import inspect_dataset
        print(json.dumps(inspect_dataset(args.output), indent=2, ensure_ascii=False))
        return 0
    if args.command == "generate":
        from .generation import generate_dataset
        base = load_config(args.config) if args.config else None
        config = _config_from_args(args, base)
        dataset = generate_dataset(args.output, config,
                                   progress=None if args.quiet else print)
        print(json.dumps(dataset.summary(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "multiscale":
        from .generation import generate_multiscale_fields
        target = generate_multiscale_fields(
            args.output, n_coarse=args.n_coarse, max_modes=args.max_modes,
            basis_type=args.basis_type, modes=args.modes, basis=args.basis)
        print(f"Крупные поля: {target}")
        return 0
    raise ValueError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
