"""Compare the same eight-branch network in two spatial bases."""

import sys

import numpy as np
import torch
from torch import nn

from eem.pod import load_basis
from eem.sno.multiscale import MultiscaleSNO

from .data import OUT, dataset
from .train import fit, score


class ParallelBranches(nn.Module):
    """Stack branch matrices for batched products without sharing weights."""

    def __init__(self, ref):
        super().__init__()
        self.scales = ref.scales
        self.gamma = ref.gamma
        self.rank = ref.output_modes
        self.width = ref.width
        self.depth = ref.depth
        self.params = nn.ParameterDict(
            {
                key.replace(".", "_"): nn.Parameter(
                    torch.stack([b.state_dict()[key] for b in ref.branches])
                )
                for key in ref.branches[0].state_dict()
            }
        )

    def forward(self, x):
        p = self.params

        def linear(z, key):
            r = z @ p[key + "_weight"].transpose(1, 2)
            return r + p[key + "_bias"][:, None, :] if key + "_bias" in p else r

        z = linear(self.scales[:, None, None] * x, "lift").sin()
        J, B = z.shape[:2]
        z = z.reshape(J, B * self.rank, self.width)
        for d in range(self.depth):
            key = f"blocks_{d}_"
            v = linear(z, key + "channels").reshape(J, B, self.rank, self.width)
            v = v.transpose(2, 3).reshape(J, B * self.width, self.rank)
            mixed = linear(v, key + "modes").reshape(J, B, self.width, self.rank)
            mixed = mixed.transpose(2, 3).reshape_as(z)
            z = z + (linear(z, key + "local") + mixed).sin() / self.depth**0.5
        out = linear(z, "project").reshape(J, B, self.rank, 2)
        return (out * self.gamma[:, None, None, None]).sum(0)


def setup(K, label):
    k, idx, _, _ = dataset(K)
    train = idx[0]
    name = f"{label}{K}"
    target = np.load(OUT / f"{name}_targets.npz")
    all_c = target["c"]
    rank = {6: 48, 20: 160}[K]
    assert all_c.shape[1] >= rank
    c = all_c[:, :rank]
    residual = target["residual"] + np.sum(abs(all_c[:, rank:]) ** 2, axis=1)
    norm = target["norm"]
    print(
        name,
        "rank",
        rank,
        "projection",
        *[np.mean(np.sqrt(residual[i] / norm[i])) * 100 for i in idx],
        flush=True,
    )
    scale = np.sqrt(np.mean(abs(c[train]) ** 2))
    x = torch.tensor(
        np.column_stack(
            ((k - k[train].mean()) / k[train].std(), np.ones(len(k)), np.zeros(len(k)))
        ),
        dtype=torch.float32,
    )
    y = torch.view_as_real(torch.tensor(c / scale, dtype=torch.complex64))
    r = torch.tensor(residual / scale**2, dtype=torch.float32)
    n = torch.tensor(norm / scale**2, dtype=torch.float32)
    torch.manual_seed(11)
    model = ParallelBranches(MultiscaleSNO(3, rank, activation="sine"))

    def loss(pred, i):
        return (
            (((pred.cpu() - y[i]).square().sum((1, 2)) + r[i]) / n[i])
            .clamp_min(1e-16)
            .sqrt()
        )

    return model, x, idx, loss, scale, all_c.shape[1]


def run(K, label, device="cpu"):
    torch.set_num_threads(1)
    model, x, idx, loss, scale, length = setup(K, label)
    name = f"{label}{K}"
    fit(model.to(device), x.to(device), idx, loss, name)
    model.cpu()
    basis = load_basis(OUT / f"{name}_basis.npz")

    def predict(ids):
        z = model(x[ids]).numpy()
        c = np.zeros((len(ids), length), complex)
        c[:, : model.rank] = scale * (z[:, :, 0] + 1j * z[:, :, 1])
        return basis.decode(c)

    score(K, name, predict)


if __name__ == "__main__":
    run(int(sys.argv[1]), *sys.argv[2:])
