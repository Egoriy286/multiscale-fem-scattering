"""Численные результаты Multiscale SNO на трёх диапазонах волнового числа.

Каждый диапазон — отдельный eem-датасет: 100 частот × 8 направлений,
одинаковые материал, сетка, split и число train/validation/test-полей.
Модели обучаются независимо (без переноса весов) для каждого диапазона:

* ``multiscale`` — MultiscaleSNO (R=20, J=8, W=8, GELU);
* ``single``     — одноветвевой коэффициентный SNO (R=20, W=46, GELU);
* ``sno``        — штатный eem SNO (Chebyshev, R=24, W=64).

Числа в отчёте — средняя индивидуальная относительная комплексная
consistent-mass FEM L2-ошибка, проценты. Случаи с k=0 (нулевое рассеянное
поле) исключены из усреднения; сам k=0 всё равно входит в validation-группу
и участвует в выборе checkpoint внутри ``PODOperator.fit``.

Запуск из корня репозитория::

    python3 eem/multiscale-sno/bands.py
    python3 eem/multiscale-sno/bands.py --bands low mid --seeds 11
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eem import __version__  # noqa: E402
from eem.datasets import DatasetConfig, generate_dataset  # noqa: E402
from eem.models import OperatorConfig, PODOperator  # noqa: E402
from eem.utils.metrics import relative_l2  # noqa: E402

BANDS = {"low": (0.0, 2.0), "mid": (0.0, 6.0), "high": (0.0, 20.0)}
DATASETS = {"low": ROOT / "data/scattering_k0_2",
            "mid": ROOT / "data/scattering_k0_6",
            "high": ROOT / "data/scattering_k0_20"}
RUN_ROOT = ROOT / "data/runs/multiscale_sno_bands"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
DEFAULT_SEEDS = (11, 29)
SPLITS = ("train", "validation", "test")

MODELS = {
    "multiscale": {
        "label": "MultiscaleSNO (J=8, W=8, D=4, GELU)",
        "settings": dict(architecture="multiscale", rank=20, width=8, depth=4,
                         branches=8, activation="gelu", learning_rate=1e-3,
                         weight_decay=1e-4, epochs=150, batch_size=50, patience=150),
    },
    "single": {
        "label": "Одноветвевой коэффициентный SNO (J=1, W=46, GELU)",
        "settings": dict(architecture="multiscale", rank=20, width=46, depth=4,
                         branches=1, scales=(1.0,), activation="gelu",
                         learning_rate=1e-3, weight_decay=1e-4, epochs=150,
                         batch_size=50, patience=150),
    },
    "sno": {
        "label": "eem SNO (Chebyshev, R=24, W=64)",
        "settings": dict(architecture="sno", rank=24, width=64, depth=4,
                         spectral_modes=24, basis="chebyshev",
                         learning_rate=5e-3, weight_decay=1e-5, epochs=150,
                         batch_size=32, patience=40),
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_stats(errors: np.ndarray) -> dict:
    errors = 100 * np.asarray(errors, dtype=np.float64)
    return {"samples": int(len(errors)), "mean_pct": float(errors.mean()),
            "median_pct": float(np.median(errors)),
            "p95_pct": float(np.percentile(errors, 95)),
            "max_pct": float(errors.max())}


def _positive_indices(dataset, split: str) -> np.ndarray:
    indices = dataset.split_indices()[SPLITS.index(split)]
    return indices[np.asarray(dataset.k0)[indices] > 0]


def _split_errors(operator: PODOperator, dataset, fields, split: str) -> np.ndarray:
    indices = _positive_indices(dataset, split)
    truth = np.asarray(fields[indices])
    prediction = operator.predict_dataset(dataset, indices)
    return relative_l2(dataset.mass_matrix, truth, prediction)


def _operator_config(kind: str, seed: int) -> OperatorConfig:
    return OperatorConfig(**MODELS[kind]["settings"], seed=seed, device="cpu").validate()


def _band_record(dataset, path: Path, seeds: tuple[int, ...]) -> dict:
    fields = dataset.u_scat
    config = dataset.config
    counts = dataset.summary()["splits"]
    record = {
        "range": [float(config.k_range[0]), float(config.k_range[1])],
        "dataset": str(path.relative_to(ROOT)),
        "dataset_config": config.to_dict(),
        "splits": counts,
        "test_k_range": [float(np.min(dataset.k0[dataset.split_indices()[2]])),
                         float(np.max(dataset.k0[dataset.split_indices()[2]]))],
        "k_zero_excluded": {"validation": int((np.asarray(dataset.k0)[
            dataset.split_indices()[1]] == 0).sum())},
        "models": {},
    }
    for kind_name in MODELS:
        model = {"label": MODELS[kind_name]["label"], "runs": {}}
        for seed in seeds:
            config = _operator_config(kind_name, seed)
            started = perf_counter()
            operator = PODOperator.fit(dataset, config, progress=None)
            seconds = perf_counter() - started
            run = {
                "seed": int(seed),
                "config": config.to_dict(),
                "parameters": int(operator.describe()["parameters"]),
                "best_epoch": int(operator.best["epoch"]),
                "selection_validation_pct": float(100 * operator.best["validation"]),
                "seconds": seconds,
                "splits": {},
                "history": operator.history,
            }
            for split in SPLITS:
                run["splits"][split] = _metric_stats(
                    _split_errors(operator, dataset, fields, split))
            if "projection_floor_pct" not in model:
                model["projection_floor_pct"] = {
                    split: _metric_stats(
                        operator.basis.projection_error(
                            np.asarray(fields[_positive_indices(dataset, split)])))
                    for split in SPLITS}
            model["parameters"] = int(operator.describe()["parameters"])
            run_path = RUN_ROOT / str(path.name) / kind_name / f"seed_{seed}"
            operator.save(run_path)
            run["operator"] = str(run_path.relative_to(ROOT))
            model["runs"][str(seed)] = run
            print(f"{path.name} {kind_name} seed={seed}: "
                  f"test={run['splits']['test']['mean_pct']:.4f}%, "
                  f"validation={run['splits']['validation']['mean_pct']:.4f}%, "
                  f"best epoch={run['best_epoch']}, {seconds:.1f}s", flush=True)
        test_means = [run["splits"]["test"]["mean_pct"] for run in model["runs"].values()]
        validation_means = [run["splits"]["validation"]["mean_pct"]
                           for run in model["runs"].values()]
        model["test_mean_pct"] = {
            "mean": float(np.mean(test_means)),
            "sd": float(np.std(test_means, ddof=1)) if len(test_means) > 1 else 0.0,
        }
        model["validation_mean_pct"] = {
            "mean": float(np.mean(validation_means)),
            "sd": float(np.std(validation_means, ddof=1)) if len(validation_means) > 1 else 0.0,
        }
        record["models"][kind_name] = model
    return record


def _write_csv(results: dict, path: Path) -> None:
    fields = ["band", "model", "label", "parameters", "seed", "split", "samples",
              "mean_pct", "median_pct", "p95_pct", "max_pct", "best_epoch", "seconds"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for band, band_record in results["bands"].items():
            for kind, model in band_record["models"].items():
                for seed, run in model["runs"].items():
                    for split, stats in run["splits"].items():
                        writer.writerow({
                            "band": band, "model": kind, "label": model["label"],
                            "parameters": model["parameters"], "seed": seed,
                            "split": split, **{key: stats[key] for key in
                                               ("samples", "mean_pct", "median_pct",
                                                "p95_pct", "max_pct")},
                            "best_epoch": run["best_epoch"], "seconds": run["seconds"],
                        })


def _save(results: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "bands.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    _write_csv(results, output / "bands.csv")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bands", nargs="+", choices=tuple(BANDS), default=list(BANDS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    selected = tuple(dict.fromkeys(args.bands))
    seeds = tuple(dict.fromkeys(args.seeds))
    torch.set_num_threads(2)

    results = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "eem_version": __version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "threads": 2,
            "sources": {
                str(path.relative_to(ROOT)): _sha256(path)
                for path in (Path(__file__), ROOT / "eem/sno/multiscale.py",
                             ROOT / "eem/models/emd.py")
            },
        },
        "protocol": {
            "bands": {name: list(range_) for name, range_ in BANDS.items()},
            "datasets": {name: str(path.relative_to(ROOT))
                         for name, path in DATASETS.items()},
            "seeds": list(seeds),
            "models": {name: {"label": model["label"], "settings": model["settings"]}
                       for name, model in MODELS.items()},
            "metric": ("relative complex consistent P1 FEM L2, percent; individual-case "
                       "mean; k=0 fields excluded from reported splits"),
            "checkpoint_selection": ("PODOperator.fit validation (includes exact-zero "
                                     "k=0 validation fields), best epoch restored"),
            "training": "independent models per band/model/seed, no warm start",
        },
        "bands": {},
    }
    for band in selected:
        path = DATASETS[band]
        print(f"[{band}] {path}", flush=True)
        dataset = generate_dataset(path, DatasetConfig(k_range=BANDS[band]), progress=None)
        results["bands"][band] = _band_record(dataset, path, seeds)
        _save(results, args.output)
    print(f"результаты: {args.output / 'bands.json'} и {args.output / 'bands.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
