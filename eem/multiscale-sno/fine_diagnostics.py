"""По-запросная диагностика fine-support протокола ранга 192.

Скрипт не обучает модель: он загружает сохранённые checkpoint'ы
fine-эксперимента (seed 11/29/47), пересчитывает ошибки на test и
объединяет их с по-запросными ошибками highk-модели N=2000 (три seed) и
POD-полом. Результат — компактный JSON для графиков методички: профиль
ошибки по волновому числу, распределение ошибок и bootstrap-интервалы.

Запуск из корня репозитория (нужны локальные fine-support данные и
checkpoint'ы)::

    python3 eem/multiscale-sno/fine_diagnostics.py

Скрипт проверяет, что пересчитанные средние каждого seed совпадают с
сохранёнными отчётами, и завершается ошибкой при расхождении.
"""

from __future__ import annotations

import argparse
import csv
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
from eem.sno import DEFAULT_SCALES, MultiscaleSNO  # noqa: E402

HIGHK = ROOT / "experiments/highk_svd_gmsfem"
CACHE = HIGHK / "cache/n2000/sno"
DATA = HIGHK / "data"
PAIRED = HIGHK / "results/paired_errors.csv"
RESULTS = Path(__file__).resolve().parent / "results"
FINE_ROOT = RESULTS / "fine_seeds"
OUTPUT = RESULTS
REFERENCE_METHOD = "Multiscale POD SVD-SNO new N=2000"
REFERENCE_SEEDS = (11, 29, 47)
DEFAULT_SEEDS = (11, 29, 47)
BANDS = {"low": (0.0, 2.0), "mid": (0.0, 6.0), "high": (0.0, 20.0)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_cache():
    if not (CACHE / "preprocessing.npz").exists():
        raise SystemExit(f"Нет fine-support кэша highk: {CACHE}")
    with np.load(CACHE / "preprocessing.npz", allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    with np.load(DATA / "samples.npz", allow_pickle=False) as archive:
        split, k0 = archive["split"], archive["k0"]
    ids = {name: np.flatnonzero(split == value)
           for value, name in enumerate(("train", "validation", "test"))}
    if not np.array_equal(ids["train"], payload["train_ids"]):
        raise ValueError("Порядок train-полей cache и samples не совпадает")
    return payload, k0, ids


def _load_highk(ids) -> dict[int, np.ndarray]:
    if not PAIRED.exists():
        raise SystemExit(f"Нет highk paired_errors.csv: {PAIRED}")
    rows = list(csv.DictReader(PAIRED.open(encoding="utf-8")))
    selected = [row for row in rows if row["method"] == REFERENCE_METHOD]
    if not selected:
        raise ValueError(f"В {PAIRED} нет метода {REFERENCE_METHOD!r}")
    grouped = {}
    for seed in REFERENCE_SEEDS:
        seed_rows = sorted((row for row in selected if int(row["seed"]) == seed),
                           key=lambda row: int(row["index"]))
        if not seed_rows:
            raise ValueError(f"Нет highk-ошибок для seed {seed}")
        indices = np.asarray([int(row["index"]) for row in seed_rows])
        if not np.array_equal(indices, ids["test"]):
            raise ValueError(f"Индексы highk seed {seed} не совпадают с test")
        grouped[seed] = np.asarray([float(row["error_percent"]) for row in seed_rows])
    return grouped


def _load_report(seed: int) -> tuple[Path, dict]:
    path = FINE_ROOT / f"seed_{seed}" / "fine_protocol.json"
    if not path.exists():
        raise SystemExit(f"Нет отчёта для seed {seed}: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if int(report["protocol"]["seed"]) != seed:
        raise ValueError(f"{path}: protocol.seed={report['protocol']['seed']} != {seed}")
    return path, report


def _checkpoint_path(report: dict) -> Path:
    raw = Path(str(report["model"]["checkpoint"]))
    path = raw if raw.is_absolute() else ROOT / raw
    if not path.exists():
        raise SystemExit(f"Нет checkpoint fine-модели: {path}")
    return path


def _check_report_consistency(reports: dict[int, dict]) -> None:
    keys = ("rank", "features", "branches", "width", "depth", "activation",
            "data", "cache", "metric")
    reference = {key: reports[next(iter(reports))]["protocol"][key] for key in keys}
    for seed, report in reports.items():
        for key in keys:
            if report["protocol"][key] != reference[key]:
                raise ValueError(
                    f"Протокол seed {seed} отличается по полю {key}: "
                    f"{report['protocol'][key]!r} != {reference[key]!r}")


def _eem_predictions(report: dict, features: np.ndarray, scale: float,
                     pairs: np.ndarray, residual: np.ndarray,
                     norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    protocol = report["protocol"]
    model = MultiscaleSNO(protocol["features"], protocol["rank"],
                          width=protocol["width"], depth=protocol["depth"],
                          branches=protocol["branches"], scales=DEFAULT_SCALES,
                          activation=protocol["activation"])
    checkpoint = torch.load(_checkpoint_path(report), map_location="cpu",
                            weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(features.astype(np.float32))
                           ).double().numpy()
    errors = np.sqrt((np.sum(((prediction - pairs / scale) * scale) ** 2,
                             axis=(1, 2)) + residual) / norm)
    return prediction, errors


def _stats(errors_pct: np.ndarray) -> dict:
    errors_pct = np.asarray(errors_pct, dtype=np.float64)
    return {"samples": int(len(errors_pct)), "mean_pct": float(errors_pct.mean()),
            "median_pct": float(np.median(errors_pct)),
            "p95_pct": float(np.percentile(errors_pct, 95)),
            "max_pct": float(errors_pct.max())}


def _band_means(k_values: np.ndarray, errors_pct: np.ndarray) -> dict:
    return {name: float(errors_pct[(k_values >= lo) & (k_values <= hi)].mean())
            for name, (lo, hi) in BANDS.items()}


def _aggregate(by_seed: dict[int, np.ndarray]) -> dict:
    """Сводка по seed'ам: среднее по seed-средним и SD (ddof=1)."""
    arrays = {seed: np.asarray(values, dtype=np.float64)
              for seed, values in by_seed.items()}
    means = np.asarray([arrays[seed].mean() for seed in sorted(arrays)])
    medians = np.asarray([np.median(arrays[seed]) for seed in sorted(arrays)])
    p95 = np.asarray([np.percentile(arrays[seed], 95) for seed in sorted(arrays)])
    result = {
        "mean_pct": float(means.mean()),
        "sd_pct": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
        "min_pct": float(means.min()),
        "max_pct": float(means.max()),
        "per_seed_mean_pct": {str(seed): float(arrays[seed].mean())
                              for seed in sorted(arrays)},
        "median_pct": float(medians.mean()),
        "p95_pct": float(p95.mean()),
    }
    return result


def _bootstrap(errors_pct: np.ndarray, *, seed: int,
               resamples: int) -> dict:
    if resamples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(errors_pct), size=(resamples, len(errors_pct)))
    sample = errors_pct[indices]
    mean = sample.mean(axis=1)
    median = np.median(sample, axis=1)
    return {
        "resamples": int(resamples),
        "rng_seed": int(seed),
        "mean_ci95_pct": [float(np.percentile(mean, 2.5)),
                          float(np.percentile(mean, 97.5))],
        "median_ci95_pct": [float(np.percentile(median, 2.5)),
                            float(np.percentile(median, 97.5))],
    }


def _check_means(label: str, computed: dict, recorded: dict, keys) -> dict:
    checks = {}
    for key in keys:
        value = float(computed[key])
        reference = float(recorded[key])
        difference = abs(value - reference)
        checks[f"{label}.{key}"] = {
            "computed_pct": value, "recorded_pct": reference,
            "absolute_difference_pct": difference,
        }
        if difference > 1e-9:
            raise ValueError(f"Среднее {label}.{key} не совпадает с отчётом: "
                             f"{value} против {reference}")
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    args = parser.parse_args(argv)
    seeds = tuple(dict.fromkeys(args.seeds))

    torch.set_num_threads(2)
    cache, k_all, ids = _load_cache()
    test = ids["test"]
    k_test = np.asarray(k_all[test], dtype=np.float64)

    # Та же нормализация признаков, что и в fine_protocol.py: highk cache
    # хранит физическое k, а eem-модель обучена на k_hat = (k - mean) / std.
    features = cache["inputs"].copy()
    features[:, 0] = ((features[:, 0] - float(cache["k_mean"])) /
                      float(cache["k_std"]))
    scale = float(cache["scale"])
    pairs = cache["pairs"]
    residual = cache["residual2"]
    norm = cache["norm2"]

    reports, report_paths, checkpoints = {}, {}, {}
    for seed in seeds:
        report_path, report = _load_report(seed)
        reports[seed] = report
        report_paths[seed] = report_path
        checkpoints[seed] = _checkpoint_path(report)
    _check_report_consistency(reports)

    eem_by_seed = {}
    checks = {}
    for seed, report in reports.items():
        _, errors = _eem_predictions(report, features, scale, pairs, residual, norm)
        eem_test = 100.0 * errors[test]
        eem_by_seed[seed] = eem_test
        evaluation = report["evaluation"]["test"]
        checks.update(_check_means(f"eem.seed_{seed}", {
            "overall": eem_test.mean(),
            **_band_means(k_test, eem_test),
        }, {
            "overall": evaluation["overall"]["mean_pct"],
            **{band: stats["mean_pct"]
               for band, stats in evaluation["by_band"].items()},
        }, ("overall", "low", "mid", "high")))

    floor_test = 100.0 * cache["floor_relative_l2"][test]
    highk = _load_highk(ids)
    highk_all = np.stack([highk[seed] for seed in REFERENCE_SEEDS])
    first = reports[seeds[0]]
    checks.update(_check_means("pod_floor", {
        "overall": floor_test.mean(),
        **_band_means(k_test, floor_test),
    }, {
        "overall": first["projection_floor"]["test"]["overall"]["mean_pct"],
        **{band: stats["mean_pct"]
           for band, stats in first["projection_floor"]["test"]["by_band"].items()},
    }, ("overall", "low", "mid", "high")))
    checks.update(_check_means("highk", {
        "overall": highk_all.mean(),
        **_band_means(k_test, highk_all.mean(axis=0)),
    }, {
        "overall": first["reference_highk"]["by_band"]["high"]["mean_pct"],
        **{band: stats["mean_pct"]
           for band, stats in first["reference_highk"]["by_band"].items()},
    }, ("overall", "low", "mid", "high")))

    eem_band_aggregate = {
        band: _aggregate({seed: values[(k_test >= lo) & (k_test <= hi)]
                          for seed, values in eem_by_seed.items()})
        for band, (lo, hi) in BANDS.items()
    }
    highk_band_aggregate = {
        band: _aggregate({seed: highk[seed][(k_test >= lo) & (k_test <= hi)]
                          for seed in REFERENCE_SEEDS})
        for band, (lo, hi) in BANDS.items()
    }

    result = {
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "fine-support test per-case diagnostics, multi-seed",
            "metric": "relative complex FEM L2, percent",
            "bands": {name: list(range_) for name, range_ in BANDS.items()},
            "reference_method": REFERENCE_METHOD,
            "reference_seeds": list(REFERENCE_SEEDS),
            "eem_seeds": list(seeds),
            "bootstrap_samples": int(args.bootstrap_samples),
            "bootstrap_seed": int(args.bootstrap_seed),
            "reports": {str(seed): str(path.relative_to(ROOT))
                        for seed, path in report_paths.items()},
            "checkpoints": {str(seed): str(path.relative_to(ROOT))
                            if path.is_relative_to(ROOT) else str(path)
                            for seed, path in checkpoints.items()},
            "checkpoint_sha256": {str(seed): _sha256(path)
                                  for seed, path in checkpoints.items()},
        },
        "provenance": {
            "eem_version": __version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "sources": {
                str(path.relative_to(ROOT)): _sha256(path)
                for path in (Path(__file__), ROOT / "eem/sno/multiscale.py")
            },
        },
        "test": {
            "samples": int(len(test)),
            "k": k_test.tolist(),
            "pod_floor_pct": floor_test.tolist(),
            "highk_n2000_error_pct": {
                str(seed): highk[seed].tolist() for seed in REFERENCE_SEEDS
            },
            "eem_error_pct_by_seed": {
                str(seed): values.tolist() for seed, values in eem_by_seed.items()
            },
        },
        "statistics": {
            "eem_by_seed": {str(seed): _stats(values)
                            for seed, values in eem_by_seed.items()},
            "eem_seed_aggregate": _aggregate(eem_by_seed),
            "eem_seed_aggregate_by_band": eem_band_aggregate,
            "highk_by_seed": {str(seed): _stats(highk[seed])
                              for seed in REFERENCE_SEEDS},
            "highk_seed_aggregate": _aggregate(highk),
            "highk_seed_aggregate_by_band": highk_band_aggregate,
            "pod_floor": _stats(floor_test),
        },
        "bootstrap": {
            "eem_by_seed": {
                str(seed): _bootstrap(values, seed=args.bootstrap_seed + seed,
                                      resamples=args.bootstrap_samples)
                for seed, values in eem_by_seed.items()
            },
            "highk_by_seed": {
                str(seed): _bootstrap(highk[seed],
                                      seed=args.bootstrap_seed + seed,
                                      resamples=args.bootstrap_samples)
                for seed in REFERENCE_SEEDS
            },
        },
        "reference_checks": checks,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "fine_diagnostics.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    print("fine-support test, eem seeds: " + ", ".join(
        f"{seed}={eem_by_seed[seed].mean():.3f}%" for seed in seeds))
    print("fine-support test, highk N=2000: "
          f"{highk_all.mean():.3f}%; POD-пол {floor_test.mean():.4f}%")
    print(f"результат: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
