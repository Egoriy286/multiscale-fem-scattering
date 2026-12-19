import csv
import time
from copy import deepcopy

import numpy as np
import torch

from eem.utils.metrics import relative_l2

from .data import OUT, dataset


def fit(model, inputs, indices, loss, name, epochs=100, batch=100):
    train, valid, _ = indices
    opt = torch.optim.Adam(
        model.parameters(), lr=0.001, weight_decay=0.0001, foreach=False
    )
    steps = (len(train) + batch - 1) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * epochs)
    rng = np.random.default_rng(11)
    best = float("inf")
    history = []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in np.array_split(rng.permutation(train), steps):
            opt.zero_grad(set_to_none=True)
            e = loss(model(inputs[idx]), idx).mean()
            e.backward()
            opt.step()
            sched.step()
            total += len(idx) * e.item()
        if epoch == 1 or epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                v = (
                    torch.cat(
                        [loss(model(inputs[i]), i) for i in np.array_split(valid, 3)]
                    )
                    .mean()
                    .item()
                )
            history.append([epoch, total / len(train), v])
            if not np.isfinite(v):
                raise FloatingPointError(name)
            if v < best:
                best = v
                state = deepcopy(model.state_dict())
                torch.save(
                    {"epoch": epoch, "validation": v, "weights": state},
                    OUT / f"{name}.pt",
                )
            print(
                name,
                epoch,
                total / len(train),
                v,
                round(time.monotonic() - start, 1),
                flush=True,
            )
            np.savetxt(
                OUT / f"{name}_curve.csv",
                history,
                delimiter=",",
                header="epoch,train,validation",
                comments="",
            )
    model.load_state_dict(state)
    return model.eval()


def score(K, name, predict):
    k, idx, u, M = dataset(K)
    with (OUT / f"{name}_errors.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["split", "id", "k", "pct"])
        for label, ids in zip(["validation", "test"], idx[1:]):
            errors = []
            for part in np.array_split(ids, 6):
                with torch.no_grad():
                    pred = predict(part)
                e = 100 * relative_l2(M, u[part], pred)
                assert np.isfinite(e).all()
                w.writerows(zip([label] * len(part), part, k[part], e))
                errors.extend(e)
            print(
                name,
                label,
                np.mean(errors),
                np.median(errors),
                np.percentile(errors, 95),
                flush=True,
            )
