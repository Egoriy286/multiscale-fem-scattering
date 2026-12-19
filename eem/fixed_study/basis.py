"""Train-only Galerkin bases via one shared real snapshot Gram matrix."""

import sys

import numpy as np
from scipy.linalg import eigh

from eem.pod import PODBasis, SVDBasis
from eem.utils.metrics import mass_norm2

from .data import OUT, dataset


def fit(K):
    k, (train, val, test), u, M = dataset(K)
    n = len(train)
    r = {6: 64, 20: 160}[K]
    mean = np.zeros(u.shape[1], complex)
    for ids in np.array_split(train, 30):
        mean += u[ids].sum(0) / n
    # Form both component Gram matrices and their cross term in float64.
    X = np.empty((2 * n, len(mean)), dtype=float)
    for sl in np.array_split(np.arange(n), 30):
        block = u[train[sl]] - mean
        X[sl] = block.real
        X[sl + n] = block.imag
    gram = np.zeros((2 * n, 2 * n))
    for j in range(0, len(mean), 4096):
        sl = slice(j, j + 4096)
        mat = M[sl].tocsr()
        nodes, local_columns = np.unique(mat.indices, return_inverse=True)
        mat = type(mat)(
            (mat.data, local_columns.astype(np.int32), mat.indptr),
            shape=(mat.shape[0], len(nodes)),
        )
        gram += X[:, sl] @ (mat @ X[:, nodes].T)
    print("gram", n, flush=True)

    def build(G, mu, part):
        v, Q = eigh((G + G.conj().T) / 2, subset_by_index=[n - r, n - 1], driver="evr")
        keep = np.flatnonzero(v > v[-1] * np.finfo(float).eps * n)[::-1]
        print("rank", len(keep), flush=True)
        s = np.sqrt(v[keep])
        coeff = Q[:, keep] / s
        if isinstance(part, tuple):
            phi = part[0].T @ coeff + 1j * (part[1].T @ coeff)
        else:
            phi = part.T @ coeff
        return PODBasis(mu, phi, s, M, float(np.trace(G).real))

    A, B, C = gram[:n, :n], gram[n:, n:], gram[:n, n:]
    pod = build(A + B + 1j * (C - C.T), mean, (X[:n], X[n:]))
    svd = SVDBasis(build(A, mean.real, X[:n]), build(B, mean.imag, X[n:]), M)
    del X
    for label, b in [("pod", pod), ("svd", svd)]:
        assert b.orthogonal_defect() < 1e-4
        name = f"{label}{K}"
        b.save(OUT / f"{name}_basis.npz")
        cs = []
        residual = []
        norm = []
        for ids in np.array_split(np.arange(len(k)), len(k) // 50):
            y = u[ids]
            c = b.encode(y)
            cs.extend(c)
            residual.extend(mass_norm2(M, y - b.decode(c)))
            norm.extend(mass_norm2(M, y))
        floor = np.sqrt(np.asarray(residual) / norm)
        print(
            name,
            b.length,
            "projection",
            *[floor[i].mean() * 100 for i in (train, val, test)],
            flush=True,
        )
        np.savez(OUT / f"{name}_targets.npz", c=cs, residual=residual, norm=norm)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
