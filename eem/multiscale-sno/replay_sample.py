"""Check legacy study weights against all original per-frequency FEM errors."""
import csv
import numpy as np
from split_study import SOURCE, load_dataset, torch, relative_l2
from eem.models.svd_sno import load_sample_study


def replay():
    torch.set_num_threads(2)
    data = load_dataset(SOURCE/'data')
    with (SOURCE/'results/metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    for n in [1000,800,600,400]:
        for multi in [True,False]:
            method = 'mscale_sno' if multi else 'sno_gelu'
            for seed in (11,29,47):
                op = load_sample_study(SOURCE,n,multiscale=multi,seed=seed)
                records = [r for r in rows if int(r['n_train'])==n and
                           int(r['seed'])==seed and r['method']==method]
                ids = np.array([int(r['index']) for r in records])
                assert np.array_equal(ids, data.split_indices()[2])
                pred = op.predict_dataset(data,ids,block=50)
                err = 100*relative_l2(data.mass_matrix,data.u_scat[ids],pred)
                ref = np.array([float(r['scattered_pct']) for r in records])
                print(n,method,seed,err.mean(),abs(err-ref).max(),flush=True)
                np.testing.assert_allclose(err,ref,rtol=0,atol=1e-4)


if __name__ == '__main__':
    replay()
