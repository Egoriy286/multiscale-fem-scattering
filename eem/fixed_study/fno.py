"""Spatial FNO with exact P1 mass loss after bilinear prolongation."""

import sys

import numpy as np
import torch
from scipy.sparse import csr_matrix

from eem.utils.metrics import mass_norm2
from gmsfem.geometry import inclusion_circles
from neural_operator.fno.model import FNO2d

from .data import OUT, dataset, geometry
from .train import fit, score

G = 40


def transfer():
    xy = (geometry()[0] + 2) * (G - 1) / 4
    ij = np.clip(np.floor(xy).astype(int), 0, G - 2)
    x, y = (xy - ij).T
    w = np.stack([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y], 1)
    col = (ij[:, 0] + G * ij[:, 1])[:, None] + np.array([0, 1, G, G + 1])
    return csr_matrix(
        (w.ravel(), col.ravel(), np.arange(len(w) + 1) * 4), shape=(len(w), G * G)
    )


def features(k, train):
    X, Y = np.meshgrid(np.linspace(-2, 2, G), np.linspace(-2, 2, G))
    mask = sum(
        ((X - x) ** 2 + (Y - y) ** 2 <= r * r).astype(float)
        for x, y, r, _ in inclusion_circles()
    )
    t = k[:, None, None]
    a = np.stack(
        np.broadcast_arrays(
            X / 2,
            Y / 2,
            1 - 0.8 * mask,
            mask,
            (t - k[train].mean()) / k[train].std(),
            np.cos(t * X),
            np.sin(t * X),
        ),
        axis=-1,
    )
    return torch.tensor(a, dtype=torch.float32)


def run(K):
    torch.manual_seed(11)
    torch.set_num_threads(1)
    k, idx, u, M = dataset(K)
    T = transfer()
    A = (T.T @ M @ T).tocsr()
    rhs = []
    norm = []
    for a in np.array_split(np.arange(len(k)), len(k) // 30):
        z = u[a]
        rhs.append((T.T @ (M @ z.T)).T)
        norm.extend(mass_norm2(M, z))
    norm = np.asarray(norm)
    scale = np.sqrt(norm[idx[0]].mean() / 16)
    rhs = torch.view_as_real(
        torch.tensor(np.concatenate(rhs) / scale, dtype=torch.complex64)
    )
    norm = torch.tensor(norm / scale**2, dtype=torch.float32)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    A.sort_indices()
    gram = torch.sparse_csr_tensor(
        A.indptr,
        A.indices,
        A.data.astype("float32"),
        size=A.shape,
        check_invariants=True,
    )

    def loss(y, i):
        z = y.cpu().reshape(len(i), G * G, 2)
        g = (
            torch.sparse.mm(gram, z.permute(1, 0, 2).reshape(G * G, -1))
            .reshape(G * G, len(i), 2)
            .transpose(0, 1)
        )
        return (
            (1 + ((g - 2 * rhs[i]) * z).sum((1, 2)) / norm[i]).clamp_min(1e-12).sqrt()
        )

    name = f"fno{K}"
    inputs = features(k, idx[0])
    net = FNO2d(input_channels=7, modes=8, width=8, depth=4, padding=0)
    np.save(OUT / f"{name}_scale.npy", scale)
    fit(net.to(device), inputs.to(device), idx, loss, name)
    net.cpu()

    def predict(ids):
        z = net(inputs[ids]).numpy().reshape(len(ids), -1, 2)
        return (T @ ((z[:, :, 0] + 1j * z[:, :, 1]) * scale).T).T

    score(K, name, predict)


if __name__ == "__main__":
    run(int(sys.argv[1]))
