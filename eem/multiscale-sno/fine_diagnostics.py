"""По-запросная диагностика fine-support протокола ранга 192.

Скрипт не обучает модель: он загружает сохранённый checkpoint
fine-эксперимента, пересчитывает ошибки на test и объединяет их с
по-запросными ошибками highk-модели N=2000 (три seed) и POD-полом.
Результат — компактный JSON для графиков методички: профиль ошибки по
волновому числу и распределение ошибок.

Запуск из корня репозитория (нужны локальные fine-support данные и
checkpoint)::

    python3 eem/multiscale-sno/fine_diagnostics.py

Скрипт проверяет, что пересчитанные средние совпадают с сохранённым
``fine_protocol.json``, и завершается ошибкой при расхождении.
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
FINE_REPORT = Path(__file__).resolve().parent / "results/fine_protocol.json"
OUTPUT = Path(__file__).resolve().parent / "results"
REFERENCE_METHOD = "Multiscale POD SVD-SNO new N=2000"
REFERENCE_SEEDS = (11, 29, 47)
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


def _load_highk(ids) -> dict[str, np.ndarray]:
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
        ks = np.asarray([float(row["k"]) for row in seed_rows])
        if not np.array_equal(indices, ids["test"]):
            raise ValueError(f"Индексы highk seed {seed} не совпадают с test")
        grouped[seed] = np.asarray([float(row["error_percent"]) for row in seed_rows])
    return grouped


def _stats(errors_pct: np.ndarray) -> dict:
    errors_pct = np.asarray(errors_pct, dtype=np.float64)
    return {"samples": int(len(errors_pct)), "mean_pct": float(errors_pct.mean()),
            "median_pct": float(np.median(errors_pct)),
            "p95_pct": float(np.percentile(errors_pct, 95)),
            "max_pct": float(errors_pct.max())}


def _band_means(k_values: np.ndarray, errors_pct: np.ndarray) -> dict:
    return {name: float(errors_pct[(k_values >= lo) & (k_values <= hi)].mean())
            for name, (lo, hi) in BANDS.items()}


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
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "data/runs/multiscale_sno_fine/seed_11/model.pt")
    parser.add_argument("--fine-report", type=Path, default=FINE_REPORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if not args.checkpoint.exists():
        raise SystemExit(f"Нет checkpoint: {args.checkpoint}")

    torch.set_num_threads(2)
    report = json.loads(args.fine_report.read_text(encoding="utf-8"))
    protocol = report["protocol"]
    cache, k_all, ids = _load_cache()
    test = ids["test"]
    k_test = np.asarray(k_all[test], dtype=np.float64)

    # Та же нормализация признаков, что и в fine_protocol.py: highk cache
    # хранит физическое k, а eem-модель обучена на k_hat = (k - mean) / std.
    features = cache["inputs"].copy()
    features[:, 0] = ((features[:, 0] - float(cache["k_mean"])) /
                      float(cache["k_std"]))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MultiscaleSNO(protocol["features"], protocol["rank"],
                          width=protocol["width"], depth=protocol["depth"],
                          branches=protocol["branches"], scales=DEFAULT_SCALES,
                          activation=protocol["activation"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(features.astype(np.float32))).double().numpy()
    scale = float(cache["scale"])
    errors = np.sqrt((np.sum(((prediction - cache["pairs"] / scale) * scale) ** 2,
                             axis=(1, 2)) + cache["residual2"]) /
                     cache["norm2"])
    eem_test = 100.0 * errors[test]
    floor_test = 100.0 * cache["floor_relative_l2"][test]

    # Сверка пересчитанных агрегатов с fine_protocol.json.
    evaluation = report["evaluation"]["test"]
    checks = _check_means("eem", {
        "overall": eem_test.mean(),
        **_band_means(k_test, eem_test),
    }, {
        "overall": evaluation["overall"]["mean_pct"],
        **{band: stats["mean_pct"] for band, stats in evaluation["by_band"].items()},
    }, ("overall", "low", "mid", "high"))
    checks.update(_check_means("pod_floor", {
        "overall": floor_test.mean(),
        **_band_means(k_test, floor_test),
    }, {
        "overall": report["projection_floor"]["test"]["overall"]["mean_pct"],
        **{band: stats["mean_pct"]
           for band, stats in report["projection_floor"]["test"]["by_band"].items()},
    }, ("overall", "low", "mid", "high")))

    highk = _load_highk(ids)
    highk_all = np.stack([highk[seed] for seed in REFERENCE_SEEDS])
    checks.update(_check_means("highk", {
        "overall": highk_all.mean(),
        **_band_means(k_test, highk_all.mean(axis=0)),
    }, {
        "overall": report["reference_highk"]["by_band"]["high"]["mean_pct"],
        **{band: stats["mean_pct"]
           for band, stats in report["reference_highk"]["by_band"].items()},
    }, ("overall", "low", "mid", "high")))

    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "fine-support test per-case diagnostics",
            "metric": "relative complex FEM L2, percent",
            "bands": {name: list(range_) for name, range_ in BANDS.items()},
            "reference_method": REFERENCE_METHOD,
            "reference_seeds": list(REFERENCE_SEEDS),
            "checkpoint": (str(args.checkpoint.relative_to(ROOT))
                           if args.checkpoint.is_relative_to(ROOT)
                           else str(args.checkpoint)),
            "checkpoint_sha256": _sha256(args.checkpoint),
            "fine_report": (str(args.fine_report.relative_to(ROOT))
                            if args.fine_report.is_relative_to(ROOT)
                            else str(args.fine_report)),
            "highk_source": str(PAIRED.relative_to(ROOT)),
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
            "eem_error_pct": eem_test.tolist(),
            "pod_floor_pct": floor_test.tolist(),
            "highk_n2000_error_pct": {
                str(seed): highk[seed].tolist() for seed in REFERENCE_SEEDS
            },
        },
        "statistics": {
            "eem": _stats(eem_test),
            "highk": _stats(highk_all.reshape(-1)),
            "highk_by_seed": {str(seed): _stats(highk[seed])
                              for seed in REFERENCE_SEEDS},
            "pod_floor": _stats(floor_test),
        },
        "reference_checks": checks,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "fine_diagnostics.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    print(f"fine-support test: {len(test)} полей; eem {eem_test.mean():.4f}%, "
          f"highk {highk_all.mean():.4f}%, POD-пол {floor_test.mean():.4f}%")
    print(f"результат: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
