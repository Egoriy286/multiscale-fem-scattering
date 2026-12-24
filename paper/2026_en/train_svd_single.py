"""Train one-branch SVD-SNO on the fixed-study data (seed 11, GELU)."""

import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eem.fixed_study.data import OUT, dataset  # noqa: E402
from eem.sno.multiscale import MultiscaleSNO  # noqa: E402

PAPER = Path(__file__).resolve().parent


def count(rank, width):
    return 4 * rank * width + 4 * (2 * width * width + width + rank * rank) + 2 * width + 4


def width_for(rank):
    target = 8 * count(rank, 8)
    return min(range(1, rank * 2 + 100), key=lambda w: abs(count(rank, w) - target))


def run(K, device):
    rank = {6: 48, 20: 160}[K]
    width = width_for(rank)
    k, idx, _u, _M = dataset(K)
    train, valid, test = idx
    target = np.load(OUT / f"svd{K}_targets.npz")
    all_c = target["c"]
    c = all_c[:, :rank]
    residual = target["residual"] + np.sum(abs(all_c[:, rank:]) ** 2, axis=1)
    norm = target["norm"]
    scale = np.sqrt(np.mean(abs(c[train]) ** 2))
    x = torch.tensor(
        np.column_stack(
            ((k - k[train].mean()) / k[train].std(), np.ones(len(k)), np.zeros(len(k)))
        ),
        dtype=torch.float32,
    )
    y = torch.view_as_real(torch.tensor(c / scale, dtype=torch.complex64))
    rloss = torch.tensor(residual / scale**2, dtype=torch.float32)
    nloss = torch.tensor(norm / scale**2, dtype=torch.float32)

    torch.manual_seed(11)
    model = MultiscaleSNO(
        3, rank, width=width, depth=4, branches=1, scales=(1.0,), activation="gelu"
    )
    print(f"K={K} rank={rank} width={width} params={sum(p.numel() for p in model.parameters())}", flush=True)
    model = model.to(device)
    xd = x.to(device)
    yd = y.to(device)
    rd = rloss.to(device)
    nd = nloss.to(device)

    def loss(pred, ids):
        return (
            (((pred - yd[ids]).square().sum((1, 2)) + rd[ids]) / nd[ids])
            .clamp_min(1e-16)
            .sqrt()
        )

    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    epochs = 100
    batch = 100
    steps = (len(train) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * epochs)
    rng = np.random.default_rng(11)
    best = float("inf")
    state = None
    history = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in np.array_split(rng.permutation(train), steps):
            opt.zero_grad(set_to_none=True)
            ids_t = torch.as_tensor(ids, dtype=torch.long, device=device)
            e = loss(model(xd[ids_t]), ids_t).mean()
            e.backward()
            opt.step()
            sched.step()
            total += len(ids) * e.item()
        if epoch == 1 or epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                vals = []
                for part in np.array_split(valid, 3):
                    ids_t = torch.as_tensor(part, dtype=torch.long, device=device)
                    vals.append(loss(model(xd[ids_t]), ids_t).cpu())
                v = torch.cat(vals).mean().item()
            history.append([epoch, total / len(train), v])
            if v < best:
                best = v
                state = deepcopy({k: p.detach().cpu() for k, p in model.state_dict().items()})
                best_epoch = epoch
            print(
                f"K={K} epoch={epoch} train={total/len(train):.6f} val={v:.6f} t={time.monotonic()-start:.1f}",
                flush=True,
            )
            np.savetxt(
                PAPER / f"svd_single{K}_curve.csv",
                history,
                delimiter=",",
                header="epoch,train,validation",
                comments="",
            )
    model.load_state_dict(state)
    model.eval()
    rows = []
    summary = {}
    with torch.no_grad():
        for split, ids in [("validation", valid), ("test", test)]:
            ids_t = torch.as_tensor(ids, dtype=torch.long, device=device)
            pred = model(xd[ids_t]).cpu()
            # exact relative error from the mass-orthogonal coefficient identity
            err = (
                100
                * torch.sqrt(
                    ((pred - y[ids]).square().sum((1, 2)) + rloss[ids]) / nloss[ids]
                ).numpy()
            )
            rows.extend(
                (K, "svd_single", split, int(i), float(k[i]), float(v))
                for i, v in zip(ids, err)
            )
            summary[split] = {
                "mean": float(err.mean()),
                "median": float(np.median(err)),
                "p95": float(np.percentile(err, 95)),
                "maximum": float(err.max()),
            }
            print(split, err.mean(), np.median(err), np.percentile(err, 95), err.max(), flush=True)
    summary.update({"epoch": int(best_epoch), "validation": float(best), "width": width, "params": int(sum(p.numel() for p in model.parameters()))})
    torch.save({"weights": state, "epoch": best_epoch, "validation": best}, PAPER / f"svd_single{K}.pt")
    (PAPER / f"svd_single{K}_summary.json").write_text(json.dumps(summary, indent=2))
    return rows


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    all_rows = []
    for K in (6, 20):
        all_rows.extend(run(K, device))
    with (PAPER / "svd_single_errors.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["K", "method", "split", "id", "k", "error_pct"])
        w.writerows(all_rows)


if __name__ == "__main__":
    main()
