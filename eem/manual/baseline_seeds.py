"""Aggregate the standard eem POD+Chebyshev-SNO baseline over training seeds.

The script loads ``data/scattering_100x8`` and the three saved seed runs,
validates that their operator configurations match (the seed may differ),
recomputes relative complex P1 FEM L2 errors on every split, and writes a
compact JSON report for later box plots and tables.

Run from the repository root::

    .venv/bin/python eem/manual/baseline_seeds.py

The default output is ``eem/manual/figures/baseline_seeds.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eem import __version__  # noqa: E402
from eem.datasets import load_dataset  # noqa: E402
from eem.models import PODOperator  # noqa: E402
from eem.utils.metrics import relative_l2  # noqa: E402

DEFAULT_DATASET = ROOT / "data/scattering_100x8"
DEFAULT_RUNS = (
    ROOT / "data/runs/sno",
    ROOT / "data/runs/sno_seed_11",
    ROOT / "data/runs/sno_seed_29",
)
DEFAULT_GMSFEM = (
    ROOT / "data/scattering_100x8/multiscale/n10_t2_m16/u_scat.npy"
)
DEFAULT_OUTPUT = ROOT / "eem/manual/figures/baseline_seeds.json"
SPLITS = ("train", "validation", "test")
CONFIG_FIELDS = (
    "architecture", "rank", "width", "depth", "spectral_modes",
    "spatial_basis", "rank_imag", "center", "basis", "branches", "scales",
    "activation", "material_rank", "learning_rate", "weight_decay",
    "epochs", "batch_size", "patience",
)
IGNORED_CONFIG_FIELDS = ("seed", "device")
SOURCE_FILES = (
    "eem/manual/baseline_seeds.py",
    "eem/datasets/loading.py",
    "eem/datasets/config.py",
    "eem/fem/model.py",
    "eem/models/emd.py",
    "eem/pod/basis.py",
    "eem/utils/metrics.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = Path(path).expanduser().resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _split_stats(errors_pct: np.ndarray) -> dict:
    values = np.asarray(errors_pct, dtype=np.float64)
    return {
        "samples": int(len(values)),
        "mean_pct": float(values.mean()),
        "median_pct": float(np.median(values)),
        "p95_pct": float(np.percentile(values, 95)),
        "max_pct": float(values.max()),
    }


def _sample_sd(values: np.ndarray):
    values = np.asarray(values, dtype=np.float64)
    return float(values.std(ddof=1)) if len(values) > 1 else None


def _aggregate_seed_stats(per_seed: list[tuple[int, dict]]) -> dict:
    """Aggregate summary statistics over seeds, not over pooled fields."""
    if not per_seed:
        raise ValueError("Нет seed-записей для агрегации")
    sample_counts = {stats["samples"] for _, stats in per_seed}
    if len(sample_counts) != 1:
        raise ValueError(f"Различается число полей по seed: {sorted(sample_counts)}")
    result = {
        "n_seeds": len(per_seed),
        "samples_per_seed": int(next(iter(sample_counts))),
    }
    means = np.asarray([stats["mean_pct"] for _, stats in per_seed], dtype=np.float64)
    result["mean"] = {
        "mean_of_seed_means_pct": float(means.mean()),
        "sample_sd_ddof1_pct": _sample_sd(means),
        "min_of_seed_means_pct": float(means.min()),
        "max_of_seed_means_pct": float(means.max()),
        "per_seed_means_pct": {str(seed): float(stats["mean_pct"])
                               for seed, stats in per_seed},
    }
    for statistic in ("median", "p95", "max"):
        values = np.asarray([stats[f"{statistic}_pct"] for _, stats in per_seed],
                            dtype=np.float64)
        result[statistic] = {
            "mean_across_seeds_pct": float(values.mean()),
            "sample_sd_ddof1_pct": _sample_sd(values),
            "min_across_seeds_pct": float(values.min()),
            "max_across_seeds_pct": float(values.max()),
            "per_seed_pct": {str(seed): float(stats[f"{statistic}_pct"])
                             for seed, stats in per_seed},
        }
    return result


def _predict_split(operator: PODOperator, dataset, indices: np.ndarray) -> np.ndarray:
    truth = np.asarray(dataset.u_scat[indices])
    prediction = operator.predict_dataset(dataset, indices)
    return relative_l2(dataset.mass_matrix, truth, prediction)


def _validate_configs(operators: list[PODOperator], run_paths: list[Path],
                      parameter_counts: list[int]) -> dict:
    if len(operators) < 1:
        raise ValueError("Нужен хотя бы один run")
    reference = operators[0].config.to_dict()
    mismatches = []
    for operator, path in zip(operators[1:], run_paths[1:]):
        config = operator.config.to_dict()
        for field in CONFIG_FIELDS:
            if config.get(field) != reference.get(field):
                mismatches.append({
                    "run": _display_path(path),
                    "field": field,
                    "reference": reference.get(field),
                    "value": config.get(field),
                })
        if config.get("seed") == reference.get("seed"):
            mismatches.append({
                "run": _display_path(path),
                "field": "seed",
                "reference": reference.get("seed"),
                "value": config.get("seed"),
                "note": "seed должны различаться",
            })
    if len(set(parameter_counts)) != 1:
        mismatches.append({
            "field": "parameters",
            "values": dict(zip((_display_path(path) for path in run_paths),
                               parameter_counts)),
            "note": "число параметров должно совпадать",
        })
    if mismatches:
        raise ValueError("Run-конфигурации не совпадают: " +
                         json.dumps(mismatches, ensure_ascii=False))
    return {
        "status": "passed",
        "n_runs": len(operators),
        "checked_fields": list(CONFIG_FIELDS),
        "ignored_fields": list(IGNORED_CONFIG_FIELDS),
        "parameters": int(parameter_counts[0]),
    }


def _gmsfem_comparison(dataset, gmsfem_path: Path, test_indices: np.ndarray) -> dict:
    if not gmsfem_path.exists():
        raise FileNotFoundError(
            "GMsFEM field file is required for the comparison but is missing: "
            f"{gmsfem_path}")
    fields = np.load(gmsfem_path, mmap_mode="r", allow_pickle=False)
    expected = (len(dataset), dataset.ndofs)
    if fields.shape != expected:
        raise ValueError(
            f"GMsFEM field file {gmsfem_path} has shape {fields.shape}, "
            f"expected {expected}")
    truth = np.asarray(dataset.u_scat[test_indices])
    approximation = np.asarray(fields[test_indices])
    errors_pct = 100.0 * relative_l2(dataset.mass_matrix, truth, approximation)
    stats = _split_stats(errors_pct)
    info_path = gmsfem_path.parent / "info.json"
    info = (json.loads(info_path.read_text(encoding="utf-8"))
            if info_path.exists() else None)
    if info is not None:
        if "samples" in info and int(info["samples"]) != len(dataset):
            raise ValueError(
                f"GMsFEM info.json говорит о {info['samples']} полях, "
                f"а датасет содержит {len(dataset)}")
        if info.get("complete") is not True:
            raise ValueError("GMsFEM-расчёт помечен как незавершённый")
        dataset_info_path = Path(dataset.directory) / "dataset_info.json"
        if dataset_info_path.exists():
            dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
            recorded = info.get("dataset_label_sha256")
            actual = dataset_info.get("sha256", {}).get("labels")
            if recorded and actual and recorded != actual:
                raise ValueError(
                    "GMsFEM info.json относится к другим меткам датасета")
        errors_by_split = info.get("relative_l2_by_split", {})
        if "test" in errors_by_split:
            difference = abs(float(errors_by_split["test"]) - stats["mean_pct"] / 100.0)
            if difference > 1e-12:
                raise ValueError(
                    "Пересчитанная GMsFEM test-ошибка не совпадает с info.json: "
                    f"расхождение {difference:.3e}")
    config_path = gmsfem_path.parent / "config.json"
    source_config = (json.loads(config_path.read_text(encoding="utf-8"))
                     if config_path.exists() else None)
    return {
        "method": "GMsFEM CG2 Type 2, 10x10, M=16",
        "source": _display_path(gmsfem_path),
        "source_info": (_display_path(info_path) if info_path.exists() else None),
        "source_config": source_config,
        "samples": stats["samples"],
        "statistics": stats,
        "per_case_test_errors_pct": [float(value) for value in errors_pct],
    }


def _pod_projection_comparison(operator: PODOperator, run_path: Path,
                               dataset, test_indices: np.ndarray) -> dict:
    truth = np.asarray(dataset.u_scat[test_indices])
    errors_pct = 100.0 * np.asarray(operator.basis.projection_error(truth))
    return {
        "method": "complex POD projection in the consistent-mass metric",
        "source_operator": _display_path(run_path),
        "source_basis": _display_path(run_path / "pod.npz"),
        "basis_rank": int(operator.basis.rank),
        "samples": int(len(errors_pct)),
        "statistics": _split_stats(errors_pct),
        "per_case_test_errors_pct": [float(value) for value in errors_pct],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--runs", type=Path, nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--gmsfem", type=Path, default=DEFAULT_GMSFEM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cpu", "auto", "mps"), default="cpu")
    args = parser.parse_args(argv)

    torch.set_num_threads(2)
    dataset = load_dataset(args.dataset)
    split_indices = dataset.split_indices()
    split_sizes = {name: int(len(indices))
                   for name, indices in zip(SPLITS, split_indices)}
    if split_sizes["test"] < 1:
        raise ValueError("Пустой test-split")

    operators = []
    run_paths = []
    for run_path in args.runs:
        if not (run_path / "model.pt").exists():
            raise FileNotFoundError(f"Нет обученного run: {run_path / 'model.pt'}")
        operators.append(PODOperator.load(run_path, device=args.device))
        run_paths.append(Path(run_path))
    parameter_counts = [int(operator.describe()["parameters"])
                        for operator in operators]
    validation = _validate_configs(operators, run_paths, parameter_counts)

    runs = []
    stats_by_split: dict[str, list[tuple[int, dict]]] = {
        name: [] for name in SPLITS
    }
    per_seed_all: list[tuple[int, dict]] = []
    for run_path, operator, parameters in zip(run_paths, operators, parameter_counts):
        seed = int(operator.config.seed)
        splits = {}
        all_errors = []
        for name, indices in zip(SPLITS, split_indices):
            errors_pct = 100.0 * _predict_split(operator, dataset, indices)
            stats = _split_stats(errors_pct)
            if name == "test":
                stats["per_case_errors_pct"] = [float(value) for value in errors_pct]
            splits[name] = stats
            stats_by_split[name].append((seed, stats))
            all_errors.append(errors_pct)
        per_seed_all.append((seed, _split_stats(np.concatenate(all_errors))))
        runs.append({
            "path": _display_path(run_path),
            "seed": seed,
            "parameters": parameters,
            "best_epoch": int(operator.best["epoch"]),
            "best_validation_pct": float(100.0 * operator.best["validation"]),
            "history_epochs": int(len(operator.history)),
            "config": operator.config.to_dict(),
            "splits": splits,
        })

    aggregate = {name: _aggregate_seed_stats(stats_by_split[name])
                 for name in SPLITS}
    aggregate["all_splits"] = _aggregate_seed_stats(per_seed_all)

    test_indices = split_indices[2]
    comparisons = {
        "gmsfem": _gmsfem_comparison(dataset, args.gmsfem, test_indices),
        "pod_projection": _pod_projection_comparison(
            operators[0], run_paths[0], dataset, test_indices),
    }

    dataset_info_path = Path(dataset.directory) / "dataset_info.json"
    dataset_info = (json.loads(dataset_info_path.read_text(encoding="utf-8"))
                    if dataset_info_path.exists() else {})
    result = {
        "schema_version": 1,
        "protocol": {
            "name": "standard eem POD+Chebyshev-SNO baseline across seeds",
            "metric": ("relative complex consistent P1 FEM L2; percent = "
                       "100 * relative_l2(mass, reference, approximation)"),
            "split_sizes": split_sizes,
            "all_splits_definition": (
                "concatenation train+validation+test, 800 fields per seed"),
            "aggregation": (
                "mean of seed means; sample SD with ddof=1 across seed "
                "statistics; min/max over seed statistics; median/p95/max "
                "seeds are averaged across seeds"),
            "config_validation": validation,
        },
        "runs": runs,
        "aggregate": aggregate,
        "comparisons": comparisons,
        "provenance": {
            "eem_version": __version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": _display_path(Path(dataset.directory)),
            "dataset_info_sha256": (_sha256(dataset_info_path)
                                    if dataset_info_path.exists() else None),
            "dataset_label_sha256": dataset_info.get("sha256", {}).get("labels"),
            "run_paths": [_display_path(path) for path in run_paths],
            "seeds": [int(operator.config.seed) for operator in operators],
            "sources": {
                relative: _sha256(ROOT / relative)
                for relative in SOURCE_FILES if (ROOT / relative).exists()
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    test = aggregate["test"]
    print(f"test: mean of seed means {test['mean']['mean_of_seed_means_pct']:.6f}% "
          f"± {test['mean']['sample_sd_ddof1_pct']:.6f}% "
          f"(min {test['mean']['min_of_seed_means_pct']:.6f}%, "
          f"max {test['mean']['max_of_seed_means_pct']:.6f}%)")
    for name in SPLITS:
        split = aggregate[name]
        print(f"{name}: {split['mean']['mean_of_seed_means_pct']:.6f}% "
              f"± {split['mean']['sample_sd_ddof1_pct']:.6f}% "
              f"({split['samples_per_seed']} fields/seed, n={split['n_seeds']})")
    print(f"GMsFEM test mean: {comparisons['gmsfem']['statistics']['mean_pct']:.6f}%")
    print(f"POD-projection test mean: "
          f"{comparisons['pod_projection']['statistics']['mean_pct']:.6f}%")
    print(f"записан {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
