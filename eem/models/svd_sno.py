"""Coefficient SVD-SNO with separate mass-weighted Re/Im bases."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from ..pod import SVDBasis
from ..sno.multiscale import MultiscaleSNO, DEFAULT_SCALES
from .emd import OperatorConfig, PODOperator, _prepare, relative_loss


@dataclass
class SVDSNOStudy:
    """Share a training-only basis and the same splits across both networks."""

    basis: SVDBasis
    normalizer: dict
    batches: dict
    metadata: dict

    @classmethod
    def prepare(cls, data, rank=20):
        train, valid, test = map(np.asarray, data.split_indices())
        if not len(train) or not len(valid):
            raise ValueError("Nonempty train and validation required")
        k = np.asarray(data.k0)
        groups = [set(k[i]) for i in (train, valid, test)]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Frequency leakage between splits")
        u = data.u_scat[train]
        basis = SVDBasis.fit(u, rank=rank, mass=data.mass_matrix, center=True)
        if (basis.rank_real, basis.rank_imag) != (rank, rank):
            raise ValueError("Requested rank exceeds numerical rank of Re or Im")
        norm = dict(k_mean=float(k[train].mean()), k_std=float(k[train].std()),
                    coefficient_scale=float(np.sqrt(np.mean(abs(basis.encode(u))**2))))
        if not (norm['k_std'] > 0 and norm['coefficient_scale'] > 0):
            raise ValueError("Degenerate training features or coefficients")
        template = PODOperator(config=OperatorConfig(rank=rank, spatial_basis='svd'),
                               basis=basis, network=None, normalizer=norm)
        batches = {name: _prepare(template, data, idx)
                   for name, idx in [('train', train), ('validation', valid)]}
        return cls(basis, norm, batches, dict(train=len(train), validation=len(valid),
                                             samples=len(k), split_strategy='frequency'))

    def fit(self, *, multiscale, seed=11, epochs=100, batch_size=50,
            check_every=5, patience=15):
        """Single GELU branch or eight sine branches, cosine per Adam update."""
        if min(epochs, batch_size, check_every, patience) < 1:
            raise ValueError("Positive training schedule required")
        rank = self.basis.length
        scales = DEFAULT_SCALES if multiscale else (1.,)
        # Match parameter count of the eight width-8 branches at this rank.
        def count(w):
            return 4*rank*w + 4*(2*w*w+w+rank*rank) + 2*w+4
        width = 8
        if not multiscale:
            target = len(DEFAULT_SCALES)*count(8)
            width = min(range(1, rank*2+100), key=lambda w: abs(count(w)-target))
        cfg = OperatorConfig(rank=rank, rank_imag=rank, spatial_basis='svd',
            architecture='multiscale', branches=len(scales), scales=scales,
            activation='sine' if multiscale else 'gelu', depth=4, width=width,
            learning_rate=.001, weight_decay=.0001, batch_size=batch_size,
            epochs=epochs, patience=patience, seed=seed, device='cpu').validate()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = MultiscaleSNO(3, rank, width=width, depth=cfg.depth,
                branches=cfg.branches, scales=scales, activation=cfg.activation)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate,
                               weight_decay=cfg.weight_decay, foreach=False)
        train, val = self.batches['train'], self.batches['validation']
        n = len(train['features'])
        steps = (n + batch_size - 1)//batch_size
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*steps)
        rng = np.random.default_rng(seed)
        history, best, stale = [], float('inf'), 0

        def loss(batch, idx):
            delta = net(batch['features'][idx]) - batch['coefficients'][idx]
            return relative_loss(delta.square().sum((1, 2)),
                                 batch['residual'][idx], batch['norm'][idx])

        for epoch in range(1, epochs+1):
            net.train()
            total = 0.
            for idx in np.array_split(rng.permutation(n), steps):
                opt.zero_grad(set_to_none=True)
                value = loss(train, idx)
                value.backward()
                opt.step()
                scheduler.step()
                total += value.item()*len(idx)
            if epoch % check_every and epoch != epochs:
                continue
            net.eval()
            with torch.no_grad():
                score = loss(val, slice(None)).item()
            if not np.isfinite(score+total):
                raise FloatingPointError("Nonfinite SVD-SNO loss")
            history.append(dict(epoch=epoch, train=total/n, validation=score))
            if score < best:
                best, state, chosen, stale = score, deepcopy(net.state_dict()), epoch, 0
            else:
                stale += 1
                if stale >= patience:
                    break
        net.load_state_dict(state)
        return PODOperator(config=cfg, basis=self.basis, network=net.eval(),
            normalizer=self.normalizer, history=history,
            dataset_info=dict(self.metadata, check_every=check_every, scheduler='cosine_per_step'),
            best=dict(epoch=chosen, validation=best, parameters=net.describe()['parameters']))


def load_sample_study(root, n_train=1000, *, multiscale=True, seed=11):
    """Import the original complex POD checkpoints without the old training package."""
    from pathlib import Path
    from ..pod import PODBasis

    root = Path(root)
    method = 'mscale_sno' if multiscale else 'sno_gelu'
    path = root/'runs'/f'n{n_train}'/method/f'seed_{seed}'/'model.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    spec = saved['config']['specification']
    if (spec['n_train'], spec['method'], spec['seed']) != (n_train, method, seed):
        raise ValueError("Mismatched sample study checkpoint")
    params = saved['config']['model']
    cache = root/'cache'/f'n{n_train}'/'sno'
    with np.load(cache/'pod.npz') as stored:
        rank = stored['modes'].shape[1]
        values = stored['eigenvalues'].clip(min=0.)
        basis = PODBasis(stored['mean'], stored['modes'], np.sqrt(values[:rank]),
                         total_energy=float(values.sum()))
    with np.load(cache/'sno_preprocessing.npz') as prep:
        norm = dict(k_mean=float(prep['k_mean']), k_std=float(prep['k_std']),
                    coefficient_scale=float(prep['scale']))
    cfg = OperatorConfig(rank=rank, architecture='multiscale', branches=len(params['scales']),
        scales=tuple(params['scales']), activation=params['activation'], width=params['width'],
        depth=params['depth'], seed=seed, device='cpu', epochs=100, batch_size=50,
        learning_rate=.001, weight_decay=.0001).validate()
    net = MultiscaleSNO(3, branches=cfg.branches, **params)
    net.load_state_dict(saved['state_dict'])
    return PODOperator(config=cfg, basis=basis, network=net.eval(), normalizer=norm,
                       dataset_info=dict(train=n_train, source=str(path)),
                       best=dict(epoch=saved['best_epoch']))
