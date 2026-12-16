"""Переобучение ``MultiscaleSNO`` на мелкой сетке (rank 192).

Используется уже подготовленный и проверенный fine-support датасет из
``experiments/highk_svd_gmsfem``: та же геометрия и материал, 122 137 узлов,
2000/200/200 train/validation/test-полей, train-only комплексный POD ранга
192. Это позволяет проверить модель при большом ранге; чисто eem-поля на
равномерной сетке h=0.02 не дают низкого POD-пола (см. README).

Модель — :class:`eem.sno.MultiscaleSNO` (J=8, W=8, D=4, R=192, sine),
обученная с нуля без low-k prior и без переноса. Результат — JSON/CSV с
ошибками по диапазонам k∈[0,2], [0,6], [0,20] и историей обучения.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eem import __version__  # noqa: E402
from eem.sno import DEFAULT_SCALES, MultiscaleSNO  # noqa: E402
from eem.utils import set_seed  # noqa: E402

HIGHK = ROOT / "experiments/highk_svd_gmsfem"
CACHE = HIGHK / "cache/n2000/sno"
DATA = HIGHK / "data"
PER_K = HIGHK / "results/per_k.csv"
OUTPUT = Path(__file__).resolve().parent / "results"
RUNS = ROOT / "data/runs/multiscale_sno_fine"
REFERENCE_METHOD = "Multiscale POD SVD-SNO new N=2000"
BANDS = {"low": (0.0, 2.0), "mid": (0.0, 6.0), "high": (0.0, 20.0)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(values: np.ndarray) -> dict:
    values = 100 * np.asarray(values, dtype=np.float64)
    return {"samples": int(len(values)), "mean_pct": float(values.mean()),
            "median_pct": float(np.median(values)),
            "p95_pct": float(np.percentile(values, 95)),
            "max_pct": float(values.max())}


def _bands(k_values: np.ndarray, values: np.ndarray) -> dict:
    return {name: _stats(values[(k_values >= lo) & (k_values <= hi)])
            for name, (lo, hi) in BANDS.items()}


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


def _reference_band_means() -> dict:
    if not PER_K.exists():
        return {}
    rows = [row for row in csv.DictReader(PER_K.open(encoding="utf-8"))
            if row["method"] == REFERENCE_METHOD]
    result = {}
    for name, (lo, hi) in BANDS.items():
        selected = [row for row in rows if lo <= float(row["k"]) <= hi]
        count = sum(int(row["count"]) for row in selected)
        if count:
            result[name] = {
                "samples": count,
                "mean_pct": float(sum(float(row["mean"]) * int(row["count"])
                                      for row in selected) / count),
            }
    return result


def _device(name: str) -> torch.device:
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("MPS недоступен")
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="готовый state_dict; тогда обучение пропускается")
    args = parser.parse_args(argv)
    checkpoint_path = args.checkpoint or RUNS / f"seed_{args.seed}" / "model.pt"
    cache, k_all, ids = _load_cache()
    device = _device(args.device)
    set_seed(args.seed)
    torch.set_num_threads(2)
    rank = int(cache["pairs"].shape[1])
    scale = float(cache["scale"])
    # В highk-кэше inputs хранит физическое k; eem-модель ждёт k_hat по train.
    features = cache["inputs"].copy()
    features[:, 0] = (features[:, 0] - float(cache["k_mean"])) / float(cache["k_std"])
    inputs = torch.from_numpy(features.astype(np.float32)).to(device)
    target = torch.from_numpy((cache["pairs"] / scale).astype(np.float32)).to(device)
    residual = torch.from_numpy(cache["residual2"].astype(np.float32)).to(device)
    norms = torch.from_numpy(cache["norm2"].astype(np.float32)).to(device)

    model = MultiscaleSNO(3, rank, width=8, depth=4, branches=8,
                          scales=DEFAULT_SCALES, activation="sine").to(device)
    history, best = [], (float("inf"), 0, None)
    started = clock()

    def losses(index):
        prediction = model(inputs[index])
        delta = (prediction - target[index]) * scale
        return torch.sqrt((delta.square().sum(dim=(1, 2)) + residual[index])
                          .clamp_min(1e-30) / norms[index].clamp_min(1e-30))

    if args.checkpoint is not None:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
        history = payload.get("history", [])
        best = (float(payload.get("best_validation", float("nan"))),
                int(payload.get("best_epoch", 0)), None)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = int(np.ceil(len(ids["train"]) / args.batch_size))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs * steps)
        rng = np.random.default_rng(args.seed)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(ids["train"])
            total = 0.0
            for start in range(0, len(order), args.batch_size):
                index = torch.from_numpy(
                    order[start:start + args.batch_size].astype(np.int64)).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = losses(index).mean()
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += float(loss.detach().cpu()) * len(index)
            if epoch != 1 and epoch % 5 and epoch != args.epochs:
                continue
            model.eval()
            with torch.no_grad():
                validation = float(losses(
                    torch.from_numpy(ids["validation"]).to(device)).mean().cpu())
            history.append({"epoch": epoch, "train": total / len(order),
                            "validation": validation, "seconds": clock() - started})
            if validation < best[0]:
                best = (validation, epoch,
                        {key: value.detach().cpu() for key, value in model.state_dict().items()})
            if epoch % 25 == 0 or epoch == args.epochs:
                print(f"epoch {epoch}: train {total / len(order):.5f}, "
                      f"validation {validation:.5f}, best {best[0]:.5f}@{best[1]}",
                      flush=True)
        model.load_state_dict(best[2])
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best[2], "best_epoch": best[1],
                    "best_validation": best[0], "history": history,
                    "config": model.describe()}, checkpoint_path)

    model.to("cpu").eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(features.astype(np.float32))
                           ).double().numpy()
    errors = np.sqrt((np.sum(((prediction - cache["pairs"] / scale) * scale) ** 2,
                             axis=(1, 2)) + cache["residual2"]) / cache["norm2"])
    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "fine support, rank 192, MultiscaleSNO from scratch",
            "data": str((DATA).relative_to(ROOT)),
            "cache": str(CACHE.relative_to(ROOT)),
            "reference_data": "highk_svd_gmsfem fine support (CG3 labels on 122137-node P1 mesh)",
            "rank": rank, "features": 3, "branches": 8, "width": 8, "depth": 4,
            "activation": "sine", "epochs": args.epochs,
            "batch_size": args.batch_size, "seed": args.seed,
            "optimizer": "Adam lr=1e-3 weight_decay=1e-4, cosine, float32 training",
            "feature_normalization": "k_hat=(k-k_mean)/k_std, cos(theta), sin(theta); train-only highk cache",
            "device": str(device), "metric": "relative complex FEM L2, percent; k=0 absent",
            "recipe": "from scratch; no low-k prior and no decoder transfer",
        },
        "provenance": {
            "eem_version": __version__, "numpy": np.__version__, "torch": torch.__version__,
            "sources": {
                str(path.relative_to(ROOT)): _sha256(path)
                for path in (Path(__file__), ROOT / "eem/sno/multiscale.py")
            },
        },
        "model": {
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "best_epoch": int(best[1]),
            "best_validation": float(best[0]),
            "history": history,
            "checkpoint": str(checkpoint_path.relative_to(ROOT))
            if checkpoint_path.is_relative_to(ROOT) else str(checkpoint_path),
            "seconds": clock() - started,
        },
        "evaluation": {
            split: {"overall": _stats(errors[ids[split]]),
                    "by_band": _bands(k_all[ids[split]], errors[ids[split]])}
            for split in ("validation", "test")
        },
        "projection_floor": {
            split: {"overall": _stats(cache["floor_relative_l2"][ids[split]]),
                    "by_band": _bands(k_all[ids[split]],
                                      cache["floor_relative_l2"][ids[split]])}
            for split in ("validation", "test")
        },
        "reference_highk": {
            "method": REFERENCE_METHOD,
            "source": str(PER_K.relative_to(ROOT)),
            "by_band": _reference_band_means(),
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fine_protocol.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    rows = []
    for split in ("validation", "test"):
        for band, stats in result["evaluation"][split]["by_band"].items():
            rows.append({"split": split, "band": band, **stats})
    with (args.output / "fine_protocol.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("test:", json.dumps(result["evaluation"]["test"]["by_band"], indent=2))
    print("highk reference:", json.dumps(result["reference_highk"]["by_band"], indent=2))
    print(f"результат: {args.output / 'fine_protocol.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
