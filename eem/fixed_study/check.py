"""Independent numerical checks on the frozen P1 queries and the saved networks."""

import csv

import numpy as np
import torch
from matplotlib.tri import Triangulation
from scipy.sparse import csr_matrix

from eem.fem.model import mass_matrix
from eem.fem.readers import read_gmsh
from eem.sno.multiscale import MultiscaleSNO
from eem.utils.metrics import relative_l2

from .data import OUT, ROOT, dataset, geometry, plan
from .fno import transfer
from .report import P, load, metrics
from .sno import ParallelBranches


def interpolation(xy, tri, nodes):
    t = Triangulation(*xy.T, tri)
    x = nodes.clip(-2 + 1e-10, 2 - 1e-10)
    idx = t.get_trifinder()(*x.T)
    assert idx.min() >= 0
    ids = tri[idx]
    a, b, c = xy[ids].transpose(1, 0, 2)
    w = np.linalg.solve(np.stack([b - a, c - a], axis=2), (x - a)[:, :, None])[:, :, 0]
    return csr_matrix(
        (
            np.column_stack([1 - w.sum(1), w]).ravel(),
            ids.ravel(),
            np.arange(0, 3 * len(ids) + 1, 3),
        ),
        shape=(len(ids), len(xy)),
    )


def refinement():
    source = ROOT / "paper/eem_p1/study"
    m = read_gmsh(source / "h0.006_10_128.msh")
    T = interpolation(*geometry(), m.coordinates)
    M = mass_matrix(m.coordinates, m.triangles)
    k, _, u, _ = dataset(20)
    for K in (6, 20):
        fine = np.load(source / f"u0.006_{K}.npy", mmap_mode="r")[0]
        coarse = u[np.flatnonzero(k == K)[0]]
        print(
            "reference check",
            K,
            len(fine),
            100 * relative_l2(M, fine, T @ coarse),
            flush=True,
        )


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    for rank in (48, 160):
        net = MultiscaleSNO(3, rank, activation="sine")
        x = torch.randn(20, 3)
        torch.testing.assert_close(
            net(x), ParallelBranches(net)(x), rtol=1e-4, atol=1e-5
        )
    np.testing.assert_allclose(transfer().sum(1), 1.0, rtol=0, atol=1e-14)
    k, s = plan()
    assert len(set(k)) == 3600
    r = np.load(OUT / "residual.npy")
    assert np.isfinite(r[1200:]).all()
    print("P1", len(k), np.max(r[1200:]), flush=True)
    with (P / "frequencies.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "k", "split", "relative_residual_new_fields"])
        w.writerows(
            (i, t, ["train", "validation", "test"][s[i]], r[i] if i >= 1200 else "")
            for i, t in enumerate(k)
        )
    for K in (6, 20):
        k, idx, u, M = dataset(K)
        assert list(map(len, idx)) == ([1500, 150, 150] if K == 6 else [3000, 300, 300])
        for name in ("pod", "svd", "fno"):
            assert (OUT / f"{name}{K}_errors.csv").exists()
            predict = load(K, name)
            for split in ["validation", "test"]:
                ids, old = metrics(K, name, split)
                with torch.no_grad():
                    e = np.concatenate(
                        [
                            100 * relative_l2(M, u[i], predict(i))
                            for i in np.array_split(ids, 6)
                        ]
                    )
                np.testing.assert_allclose(e, old, atol=1e-4, rtol=1e-5)
                print("replay", K, name, split, np.max(abs(e - old)), flush=True)
            del predict


if __name__ == "__main__":
    verify()
    refinement()
