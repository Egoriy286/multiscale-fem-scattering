"""Агрегация per-seed fine-support отчётов ранга 192.

Читает ``results/fine_seeds/seed_<seed>/fine_protocol.json`` для каждого
запрошенного seed, проверяет совместимость протоколов и пишет один
multi-seed JSON. Обучение не выполняется; скрипт использует только CPU.

Запуск из корня репозитория::

    python3 eem/multiscale-sno/fine_multiseed.py
    python3 eem/multiscale-sno/fine_multiseed.py --seeds 11 29 47 \
        --output eem/multiscale-sno/results/fine_multiseed.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eem import __version__  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
REPORTS = RESULTS / "fine_seeds"
DEFAULT_SEEDS = (11, 29, 47)
DEFAULT_OUTPUT = RESULTS / "fine_multiseed.json"
SCHEMA_VERSION = 1
SPLITS = ("test", "validation")
BANDS = ("low", "mid", "high")
STAT_FIELDS = ("samples", "mean_pct", "median_pct", "p95_pct", "max_pct")
AGGREGATE_FIELDS = ("mean_pct", "median_pct", "p95_pct")
PROTOCOL_FIELDS = (
    "name", "data", "cache", "reference_data",
    "rank", "features", "branches", "width", "depth",
    "activation", "epochs", "batch_size", "optimizer",
    "feature_normalization", "metric", "recipe",
)
SOURCE_FILES = (
    Path(__file__),
    ROOT / "eem/multiscale-sno/fine_protocol.py",
    ROOT / "eem/sno/multiscale.py",
)


def _fail(message: str) -> NoReturn:
    raise SystemExit(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _require(container, key: str, seed: int, context: str):
    if not isinstance(container, dict) or key not in container:
        _fail(f"seed {seed}: отсутствует поле {context}.{key}")
    return container[key]


def _validate_stats(stats, seed: int, context: str) -> None:
    if not isinstance(stats, dict):
        _fail(f"seed {seed}: {context} должно быть объектом со статистикой")
    for field in STAT_FIELDS:
        value = _require(stats, field, seed, context)
        if field == "samples":
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                _fail(f"seed {seed}: {context}.{field} должно быть целым >= 0")
        elif (isinstance(value, bool)
              or not isinstance(value, (int, float))
              or not np.isfinite(value)):
            _fail(f"seed {seed}: {context}.{field} должно быть конечным числом")


def _validate_split(split_result, seed: int, context: str) -> None:
    if not isinstance(split_result, dict):
        _fail(f"seed {seed}: {context} должно быть объектом")
    overall = _require(split_result, "overall", seed, context)
    by_band = _require(split_result, "by_band", seed, context)
    if not isinstance(by_band, dict) or set(by_band) != set(BANDS):
        _fail(f"seed {seed}: {context}.by_band должен содержать {list(BANDS)}")
    _validate_stats(overall, seed, f"{context}.overall")
    for band in BANDS:
        _validate_stats(_require(by_band, band, seed, f"{context}.by_band"),
                        seed, f"{context}.by_band.{band}")


def _validate_model(model, seed: int) -> None:
    if not isinstance(model, dict):
        _fail(f"seed {seed}: model должен быть объектом")
    parameters = _require(model, "parameters", seed, "model")
    if isinstance(parameters, bool) or not isinstance(parameters, int) or parameters < 0:
        _fail(f"seed {seed}: model.parameters должно быть целым >= 0")
    best_epoch = _require(model, "best_epoch", seed, "model")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int):
        _fail(f"seed {seed}: model.best_epoch должно быть целым")
    best_validation = _require(model, "best_validation", seed, "model")
    if (isinstance(best_validation, bool)
            or not isinstance(best_validation, (int, float))
            or not np.isfinite(best_validation)):
        _fail(f"seed {seed}: model.best_validation должно быть конечным числом")


def _validate_report(report, seed: int, path: Path) -> None:
    if not isinstance(report, dict):
        _fail(f"seed {seed}: отчёт {path} должен быть JSON-объектом")
    version = _require(report, "schema_version", seed, "report")
    if version != SCHEMA_VERSION:
        _fail(f"seed {seed}: schema_version={version!r}, ожидалось {SCHEMA_VERSION}")

    protocol = _require(report, "protocol", seed, "report")
    report_seed = _require(protocol, "seed", seed, "protocol")
    if (isinstance(report_seed, bool) or not isinstance(report_seed, int)
            or report_seed != seed):
        _fail(f"seed {seed}: protocol.seed={report_seed!r} не совпадает с {seed}")

    evaluation = _require(report, "evaluation", seed, "report")
    for split in SPLITS:
        _validate_split(_require(evaluation, split, seed, "evaluation"),
                        seed, f"evaluation.{split}")

    floor = _require(report, "projection_floor", seed, "report")
    _validate_split(_require(floor, "test", seed, "projection_floor"),
                    seed, "projection_floor.test")

    _validate_model(_require(report, "model", seed, "report"), seed)

    highk = _require(report, "reference_highk", seed, "report")
    by_band = _require(highk, "by_band", seed, "reference_highk")
    if not isinstance(by_band, dict) or set(by_band) != set(BANDS):
        _fail(f"seed {seed}: reference_highk.by_band должен содержать {list(BANDS)}")


def _read_report(seed: int) -> tuple[dict, Path]:
    path = REPORTS / f"seed_{seed}" / "fine_protocol.json"
    if not path.is_file():
        _fail(f"seed {seed}: нет отчёта {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"seed {seed}: не удалось прочитать {path}: {error}")
    _validate_report(report, seed, path)
    return report, path


def _sample_counts(report: dict) -> dict:
    counts = {}
    for split in SPLITS:
        split_result = report["evaluation"][split]
        counts[(split, "overall")] = split_result["overall"]["samples"]
        for band in BANDS:
            counts[(split, band)] = split_result["by_band"][band]["samples"]
    return counts


def _aggregate_stat(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else None,
        "min": float(array.min()),
        "max": float(array.max()),
        "per_seed": [float(value) for value in array],
    }


def _aggregate_split(reports: list[dict], split: str) -> dict:
    def aggregate_container(getter) -> dict:
        containers = [getter(report) for report in reports]
        samples = int(containers[0]["samples"])
        result = {"samples": samples}
        for field in AGGREGATE_FIELDS:
            result[field] = _aggregate_stat([float(container[field])
                                             for container in containers])
        return result

    return {
        "overall": aggregate_container(
            lambda report: report["evaluation"][split]["overall"]),
        "by_band": {
            band: aggregate_container(
                lambda report, band=band:
                report["evaluation"][split]["by_band"][band])
            for band in BANDS
        },
    }


def aggregate(seeds) -> dict:
    seeds = tuple(sorted(dict.fromkeys(int(seed) for seed in seeds)))
    if not seeds:
        _fail("нужен хотя бы один seed")

    reports = []
    input_records = []
    for seed in seeds:
        report, path = _read_report(seed)
        reports.append(report)
        input_records.append({
            "seed": seed,
            "path": _display_path(path),
            "sha256": _sha256(path),
        })

    first, first_seed = reports[0], seeds[0]
    first_protocol = first["protocol"]
    for field in PROTOCOL_FIELDS:
        expected = _require(first_protocol, field, first_seed, "protocol")
        for seed, report in zip(seeds[1:], reports[1:]):
            actual = _require(report["protocol"], field, seed, "protocol")
            if actual != expected:
                _fail(f"Несовпадение protocol.{field}: "
                      f"seed {first_seed}={expected!r}, seed {seed}={actual!r}")

    expected_parameters = int(first["model"]["parameters"])
    expected_counts = _sample_counts(first)
    for seed, report in zip(seeds[1:], reports[1:]):
        parameters = int(report["model"]["parameters"])
        if parameters != expected_parameters:
            _fail(f"Несовпадение model.parameters: seed {first_seed}="
                  f"{expected_parameters}, seed {seed}={parameters}")
        counts = _sample_counts(report)
        if counts != expected_counts:
            _fail(f"Несовпадение размеров test/validation: "
                  f"seed {first_seed}={expected_counts}, seed {seed}={counts}")
        for name in ("projection_floor", "reference_highk"):
            if report[name] != first[name]:
                _fail(f"Несовпадение {name} у seed {seed} и seed {first_seed}")

    per_seed = {}
    for seed, report in zip(seeds, reports):
        model = report["model"]
        evaluation = report["evaluation"]
        per_seed[str(seed)] = {
            "seed": seed,
            "device": report["protocol"].get("device"),
            "model": {
                "parameters": int(model["parameters"]),
                "best_epoch": int(model["best_epoch"]),
                "best_validation": float(model["best_validation"]),
            },
            "evaluation": {
                split: {
                    "overall": dict(evaluation[split]["overall"]),
                    "by_band": {
                        band: dict(evaluation[split]["by_band"][band])
                        for band in BANDS
                    },
                }
                for split in SPLITS
            },
        }
        if "checkpoint" in model:
            per_seed[str(seed)]["model"]["checkpoint"] = model["checkpoint"]

    protocol = {field: first_protocol[field] for field in PROTOCOL_FIELDS}
    provenance = {
        "eem_version": __version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "sources": {},
    }
    for path in SOURCE_FILES:
        if not path.is_file():
            _fail(f"для provenance не найден исходник {path}")
        provenance["sources"][_display_path(path)] = _sha256(path)

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "protocol": protocol,
        "aggregation": {
            "per_seed_order": list(seeds),
            "statistics": list(AGGREGATE_FIELDS),
            "sd": "sample SD across seeds (ddof=1); null when fewer than 2 seeds",
            "bands": {"low": [0.0, 2.0], "mid": [0.0, 6.0],
                      "high": [0.0, 20.0]},
        },
        "per_seed": per_seed,
        "aggregate": {
            split: _aggregate_split(reports, split) for split in SPLITS
        },
        "projection_floor": first["projection_floor"],
        "reference_highk": first["reference_highk"],
        "inputs": input_records,
        "provenance": provenance,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                        help="seed'ы отчётов (по умолчанию: 11 29 47)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="выходной multi-seed JSON")
    args = parser.parse_args(argv)
    seeds = sorted(dict.fromkeys(args.seeds))
    result = aggregate(seeds)
    if len(seeds) < 2:
        print("внимание: для одного seed sample SD не определена (в JSON — null)",
              file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    overall = result["aggregate"]["test"]["overall"]
    print(f"fine-support multi-seed: seeds={seeds}")
    print("test overall mean_pct:",
          json.dumps(overall["mean_pct"], ensure_ascii=False))
    print(f"результат: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
