from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from eem.datasets import load_dataset
from eem.models import PODOperator
torch.set_num_threads(1)
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
colors=['#ad4021','#12578d','#009081','#824697','#bb8105','#535860']
names=['GMsFEM II','SNO Чебышёв','SNO Фурье','SNO SVD','Одна ветвь','Восемь ветвей','POD 20','POD 24','SVD 24+24']
rows=[]
fig,ax=plt.subplots(1,3,figsize=(9,2.95),layout='constrained')
for a,b in zip(ax,[2,6,20]):
 root=Path('../../data/scattering_k0_'+str(b))
 d=load_dataset(root)
 I=d.split_indices()[2]
 U=np.asarray(d.u_scat[I])
 k=d.k0[I]
 assert len(I)==128 and min(k)>0
 preds={'GMsFEM II':np.load(f'g{b}.npy')}
 E={names[0]:[100*d.relative_l2(U,preds[names[0]])]}
 for j,kind in enumerate(['sno','fourier','svd','single','multiscale'],1):
  for seed in (11,29):
   p=Path(f'extra/{kind}{b}_{seed}') if j in (2,3) else Path('../../data/runs/multiscale_sno_bands')/root.name/kind/f'seed_{seed}'
   op=PODOperator.load(p,device='cpu')
   v=op.predict_dataset(d,I)
   if seed==11: preds[names[j]]=v
   e=100*d.relative_l2(U,v)
   E.setdefault(names[j],[]).append(e)
   proj=100*op.basis.projection_error(U)
   assert (proj<=e+1e-6).all()
   E[names[{1:7,2:7,3:8,4:6,5:6}[j]]]=[proj]
 for j,n in enumerate(names):
  es=np.asarray(E[n])
  z=es.mean(0)
  for seed,err in zip([11,29] if len(es)>1 else [0],es):
   rows.extend(zip([b]*128,[n]*128,[seed]*128,I,k,d.theta[I],err))
  print(b,n,*np.round([z.mean(),np.median(z),np.percentile(z,95),z.max(),*es.mean(1)],4))
  if j in (0,1,7):
   a.plot(np.unique(k),[z[k==x].mean() for x in np.unique(k)],['o-','s-','^--'][[0,1,7].index(j)],color=colors[min(j,5)],ms=3,lw=1.25,label=n)
 a.set(xlabel='$k$',title=f'$K={b}$',yscale='log',xlim=(0,b))
 a.grid(alpha=.22,which='both')
 if b==2:
  a.set_ylabel('Средняя ошибка, %')
  a.legend(fontsize=8,frameon=False)
 if b==6:
  i=np.argmax(k)
  print('map',k[i],d.theta[I[i]])
  g=np.load(root/'geometry.npz')
  f,axes=plt.subplots(1,3,figsize=(8,2.65),layout='constrained')
  for aa,u,n in zip(axes,[U,preds[names[0]],preds[names[1]]],['Эталон P1','GMsFEM II','SNO Чебышёв']):
   im=aa.tripcolor(*g['dof_coords'].T,g['triangles'],u[i].real,shading='gouraud',cmap='RdBu_r',vmin=-2,vmax=2,rasterized=True)
   print(n,abs(u[i].real).max())
   for x,y,r,_ in g['etal_circles']: aa.add_patch(plt.Circle((x,y),r,fill=False,lw=.45))
   aa.set(aspect='equal',title=n,xticks=[-2,0,2],yticks=[-2,0,2])
  lim=max(abs(u[i].real).max() for u in [U,preds[names[0]],preds[names[1]]])
  for aa in axes: aa.collections[0].set_clim(-lim,lim)
  f.colorbar(im,ax=axes,shrink=.83)
  f.savefig('fields.pdf',dpi=300)
fig.savefig('profiles.pdf')
with open('errors.csv','w') as f:
 w=csv.writer(f);w.writerow(['K','method','seed','index','k','theta','error_pct']);w.writerows(rows)
