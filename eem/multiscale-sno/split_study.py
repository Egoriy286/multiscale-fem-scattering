"""Run from project root with PYTHONPATH=. and the frozen sample study data."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from eem.models.svd_sno import SVDSNOStudy
from eem.models import PODOperator
from eem.utils.metrics import relative_l2
from experiments.multiscale_sample_study.dataset import load_dataset, training_view

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'experiments/multiscale_sample_study'
OUT = ROOT/'data/runs/svd_sno_study'


def run(data, n):
    view = training_view(data, n)
    _, _, test = view.split_indices()
    study = SVDSNOStudy.prepare(view)
    truth = view.u_scat[test]
    floor = 100*study.basis.projection_error(truth)
    print(n, 'projection', floor.mean(), flush=True)
    for seed in (11, 29, 47):
        for multi in (True, False):
            method = 'ms_svd_sno' if multi else 'svd_sno'
            dest = OUT/f'n{n}'/method/f'seed{seed}'
            model = study.fit(multiscale=multi, seed=seed)
            model.save(dest)
            saved = PODOperator.load(dest, device='cpu')
            pred = saved.predict_dataset(view, test)
            np.testing.assert_allclose(pred[:2], model.predict_dataset(view, test[:2]), atol=1e-5)
            errors = 100*relative_l2(view.mass_matrix, truth, pred)
            assert np.isfinite(errors).all() and np.all(errors >= floor-1e-6)
            print(n, method, seed, model.best, errors.mean(), flush=True)
            with (dest/'errors.csv').open('w') as f:
                w = csv.writer(f)
                w.writerow(['n_train','method','seed','index','k','error_pct','projection_pct'])
                w.writerows((n,method,seed,i,view.k0[i],e,p) for i,e,p in zip(test,errors,floor))


if __name__ == '__main__':
    torch.set_num_threads(2)
    data = load_dataset(SOURCE/'data')
    for n in list(map(int, sys.argv[1:])) or [1000,800,600,400]:
        run(data,n)
