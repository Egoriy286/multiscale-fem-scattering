"""Best representation errors on held-out frequencies, independent of network weights."""

import csv

import numpy as np
from scipy.sparse.linalg import splu

from eem.utils.metrics import relative_l2

from .data import OUT, ROOT, dataset
from .fno import transfer


def measure():
    T = transfer()
    k, idx, u, M = dataset(20)
    lu = splu((T.T @ M @ T).tocsc())
    G = T.T @ M
    with (ROOT / "paper/eem_fixed/projections.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(["K", "split", "method", "rank", "mean_pct"])
        for K, r in [(6, 48), (20, 160)]:
            for split, ind in zip(["validation", "test"], idx[1:]):
                ids = ind[k[ind] <= K]
                errors = []
                for j in np.array_split(ids, len(ids) // 15):
                    field = u[j]
                    rhs = G @ field.T
                    z = lu.solve(rhs.real) + 1j * lu.solve(rhs.imag)
                    errors.extend(100 * relative_l2(M, field, (T @ z).T))
                w.writerow([K, split, "fno", 0, np.mean(errors)])
                for label in ("pod", "svd"):
                    t = np.load(OUT / f"{label}{K}_targets.npz")
                    for rank in (20, r):
                        residual = t["residual"][ids] + np.sum(
                            abs(t["c"][ids, rank:]) ** 2, 1
                        )
                        e = 100 * np.sqrt(residual / t["norm"][ids])
                        w.writerow([K, split, label, rank, e.mean()])


if __name__ == "__main__":
    measure()
