"""Export the validation-selected architecture for PODOperator inference."""

import json

import numpy as np
import torch

from eem.models import OperatorConfig, PODOperator
from eem.pod import load_basis
from eem.sno.multiscale import MultiscaleSNO
from gmsfem.geometry import inclusion_circles

from .data import OUT, ROOT, dataset, geometry
from .sno import setup


def export(K, kind):
    name = f"{kind}{K}"
    state = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
    parallel, x, idx, _, scale, _ = setup(K, kind)
    parallel.load_state_dict(state["weights"])
    rank = parallel.rank
    net = MultiscaleSNO(3, rank, activation="sine")
    net.scales.data.copy_(parallel.scales.detach())
    net.gamma.data.copy_(parallel.gamma.detach())
    for i, b in enumerate(net.branches):
        b.load_state_dict(
            {
                key: parallel.params[key.replace(".", "_")][i].detach()
                for key in b.state_dict()
            }
        )
    basis = load_basis(OUT / f"{name}_basis.npz")
    if kind == "svd":
        for b in (basis.real, basis.imag):
            b.modes = b.modes[:, :rank]
            b.singular_values = b.singular_values[:rank]
    k = dataset(K)[0][idx[0]]
    cfg = OperatorConfig(
        rank=rank,
        architecture="multiscale",
        spatial_basis=kind,
        width=8,
        depth=4,
        activation="sine",
        learning_rate=0.001,
        weight_decay=0.0001,
        seed=11,
        epochs=100,
        batch_size=100,
        device="cpu",
    ).validate()
    model = PODOperator(
        config=cfg,
        basis=basis,
        network=net.eval(),
        normalizer={"k_mean": k.mean(), "k_std": k.std(), "coefficient_scale": scale},
        best={"epoch": state["epoch"], "validation": state["validation"]},
        dataset_info={
            "theta": 0.0,
            "k_min": 0.1,
            "k_max": K,
            "train": len(k),
            "samples": len(x),
        },
    )
    path = OUT / f"selected_K{K}"
    model.save(path)
    xy, t = geometry()
    np.savez_compressed(
        path / "geometry.npz",
        dof_coords=xy,
        triangles=t,
        etal_circles=inclusion_circles(),
    )
    saved = PODOperator.load(path, device="cpu")
    assert saved.geometry().nodes == 53246
    with torch.no_grad():
        a = parallel(x[idx[2]])
        b = saved.network(x[idx[2]])
        diff = float((a - b).abs().max())
        print(name, "maximum coefficient difference", diff)
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)


if __name__ == "__main__":
    torch.set_num_threads(1)
    win = json.loads((ROOT / "paper/eem_fixed/summary.json").read_text())["chosen"]
    for K in (6, 20):
        export(K, win)
