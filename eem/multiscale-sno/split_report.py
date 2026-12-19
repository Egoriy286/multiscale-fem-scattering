"""Rebuild the article's SVD-SNO figures from individual P1 errors."""
from split_study import SOURCE, OUT, ROOT
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

PAPER = ROOT/'paper/eem_p1'
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors = ['#9f3e18','#006c65','#b17a0a','#214e9b']
names = ['SVD-SNO','MS-SVD-SNO','POD-SNO','MS-POD-SNO']
methods = ['svd_sno','ms_svd_sno','sno_gelu','mscale_sno']


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    base = read(SOURCE/'results/metrics.csv')
    sizes = [400,600,800,1000]
    seeds = [11,29,47]
    means = []
    with (PAPER/'sno_samples.csv').open('w') as stream:
        w = csv.writer(stream)
        w.writerow(['train','model','seed','index','k','error_pct'])
        for n in sizes:
            E = np.empty((4,3,100))
            for j,method in enumerate(methods):
                for s,seed in enumerate(seeds):
                    rows = (read(OUT/f'n{n}'/method/f'seed{seed}'/'errors.csv') if j<2 else
                            [r for r in base if r['method']==method and int(r['seed'])==seed
                             and int(r['n_train'])==n])
                    assert [int(r['index']) for r in rows]==list(range(100,200))
                    k = np.array([float(r['k']) for r in rows])
                    if (n,j,s)==(400,0,0):
                        grid = k
                    np.testing.assert_allclose(grid,k,atol=1e-12,rtol=0)
                    E[j,s] = [float(r['error_pct' if j<2 else 'scattered_pct']) for r in rows]
                    w.writerows((n,names[j],seed,idx,x,e) for idx,x,e in zip(range(100,200),k,E[j,s]))
            means.append(E.mean(2))
            print(n, np.round(means[-1].mean(1),4),np.round(means[-1].std(1,ddof=1),4))
    stats = np.array(means)
    f,(a,b) = plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
    for j,name in enumerate(names):
        y=stats[:,j,:]
        a.plot(sizes,y.mean(1),['o-','s-','o--','s--'][j],ms=4,label=name,color=colors[j])
        a.fill_between(sizes,y.min(1),y.max(1),alpha=.13,color=colors[j])
    a.axhline(7.80411,color='#555555',ls=':',label='GMsFEM II')
    a.set(xticks=sizes,yscale='log',xlabel='Обучающих полей',ylabel='Средняя ошибка, %')
    a.legend(fontsize=8,frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.20))
    for j in [0,1]:
        b.plot(grid,E[j].mean(0),color=colors[j],lw=1.2,label=names[j])
    b.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.20))
    b.set(yscale='log',xlabel='Волновое число k',ylabel='Ошибка при 1000 полях, %')
    for ax in (a,b):
        ax.grid(alpha=.22,which='both')
    f.savefig(PAPER/'sno_samples.pdf')
    with (PAPER/'sno_bands.csv').open('w') as stream:
        for K in (2,6,20):
            for method in methods[:2]:
                rows=[]
                for seed in seeds[:2]:
                    chunk=read(OUT/f'K{K}'/method/f'seed{seed}'/'errors.csv')
                    assert len(chunk)==128
                    rows.extend(chunk)
                if not stream.tell():
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                print(K,method,*[np.mean([float(r[c]) for r in rows])
                                  for c in ['error_pct','projection_pct']])


if __name__=='__main__':
    main()
