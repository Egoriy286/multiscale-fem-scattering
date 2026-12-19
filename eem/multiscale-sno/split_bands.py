"""Apply the coefficient architectures to the article's three P1 splits."""
import sys
import csv
import torch
from split_study import ROOT, OUT, SVDSNOStudy, PODOperator, relative_l2
from eem.datasets import load_dataset


def run(b):
    data = load_dataset(ROOT/f'data/scattering_k0_{b}')
    study = SVDSNOStudy.prepare(data)
    test = data.split_indices()[2]
    u = data.u_scat[test]
    floor = 100*study.basis.projection_error(u)
    for seed in [11,29]:
        for multi in [True,False]:
            method = 'ms_svd_sno' if multi else 'svd_sno'
            dest = OUT/f'K{b}'/method/f'seed{seed}'
            model = study.fit(multiscale=multi,seed=seed)
            model.save(dest)
            pred = PODOperator.load(dest,device='cpu').predict_dataset(data,test)
            err = 100*relative_l2(data.mass_matrix,u,pred)
            assert (err >= floor-1e-6).all()
            print(b,method,seed,err.mean(),floor.mean(),flush=True)
            with (dest/'errors.csv').open('w') as f:
                w = csv.writer(f)
                w.writerow(['K','method','seed','index','k','theta','error_pct','projection_pct'])
                w.writerows((b,method,seed,i,data.k0[i],data.theta[i],e,p)
                            for i,e,p in zip(test,err,floor))


if __name__ == '__main__':
    torch.set_num_threads(1)
    for b in list(map(int,sys.argv[1:])) or [2,6,20]:
        run(b)
