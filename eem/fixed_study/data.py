import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from eem.fem.model import load_mesh, mass_matrix, material_from_case
from eem.fem.solver import HelmholtzSolver

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "experiments/multiscale_sample_study/data"
OUT = ROOT / "data/fixed_study"
OUT.mkdir(parents=True, exist_ok=True)
N = 53246


def plan():
    source = np.load(OLD / "samples.npz")
    k, split = source["k0"], source["split"]
    assert np.all(source["theta"] == 0) and len(k) == 1200
    rng = np.random.default_rng(62120)
    for lo, hi, n in [(4, 6, 500), (6, 20, 1500)]:
        for label, count in [
            (0, n),
            (1, 50 if hi == 6 else 150),
            (2, 50 if hi == 6 else 150),
        ]:
            x = (np.arange(count) + rng.uniform(0.15, 0.85, count)) / count
            if label == 0:
                x[-1] = 1.0
            k = np.r_[k, lo + (hi - lo) * x]
            split = np.r_[split, np.full(count, label)]
    assert len(np.unique(k)) == len(k)
    return k, split


def geometry():
    with np.load(OLD / "reference_problem.npz") as d:
        return d["coordinates"], d["triangles"]


def init():
    k, split = plan()
    if (OUT / "samples.npz").exists():
        with np.load(OUT / "samples.npz") as saved:
            np.testing.assert_array_equal(saved["k"], k)
            np.testing.assert_array_equal(saved["split"], split)
    else:
        np.savez(OUT / "samples.npz", k=k, split=split)
    if not (OUT / "fields.npy").exists():
        a = np.lib.format.open_memmap(
            OUT / "fields.npy", mode="w+", dtype=np.complex128, shape=(len(k), N)
        )
        a[:1200] = np.load(OLD / "u_scat.npy", mmap_mode="r")
        a.flush()
        np.save(OUT / "residual.npy", np.full(len(k), np.nan))


def solve(worker, workers):
    k, _split = plan()
    mesh = load_mesh(OLD / "etal.msh", quadrature_order=8)
    mat = material_from_case(mesh)
    solver = HelmholtzSolver(mesh, max_factors=1)
    D, order = cKDTree(mesh.coordinates).query(geometry()[0])
    assert D.max() < 1e-10 and len(set(order)) == N
    a = np.load(OUT / "fields.npy", mmap_mode="r+")
    res = np.load(OUT / "residual.npy", mmap_mode="r+")
    for i in [0, 500, 1199]:
        v = solver.solve(mat, k[i])[order]
        diff = np.linalg.norm(v - a[i]) / np.linalg.norm(a[i])
        print("anchor", i, diff, flush=True)
        assert diff < 1e-8
    for i in range(1200 + worker, len(k), workers):
        if np.isfinite(res[i]):
            continue
        u = solver.solve(mat, k[i])
        problem = solver.problem(mat, k[i], (1.0, 0.0))
        r = np.linalg.norm(problem.operator @ u - problem.rhs) / np.linalg.norm(
            problem.rhs
        )
        assert r < 1e-8
        a[i] = u[order]
        res[i] = r
        if (i - 1200 - worker) % (25 * workers) == 0:
            print(i, k[i], r, flush=True)
    a.flush()
    res.flush()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        init()
    else:
        solve(*map(int, sys.argv[1:]))


def dataset(K):
    k, s = plan()
    n = np.count_nonzero(k <= K)
    assert K in (6, 20) and np.all(k[:n] <= K)
    if not np.isfinite(np.load(OUT / "residual.npy")[1200:n]).all():
        raise RuntimeError("Incomplete P1 labels")
    return (
        k[:n],
        [np.flatnonzero(s[:n] == j) for j in range(3)],
        np.load(OUT / "fields.npy", mmap_mode="r")[:n],
        mass_matrix(*geometry()),
    )
