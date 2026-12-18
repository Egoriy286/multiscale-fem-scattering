import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
from eem.datasets import load_dataset
from eem.models import PODOperator
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=['#12578d','#ad4021','#007668','#79409a']
f,axs=plt.subplots(1,3,figsize=(9,3),layout='constrained')
data=np.array([list(map(float,l.split()[1:])) for l in open('mesh.log') if l.startswith('DATA')])
np.savetxt('mesh.csv',data,delimiter=',',header='h,N,alpha,n,G_vs_P1h,P1h_vs_P1ref,G_vs_P1ref',comments='')
for j,a in enumerate(axs):
 for i,(al,n) in enumerate([(0.8,2),(.5,5),(.2,10)]):
  z=data[data[:,2]==al][1 if j==0 else 0:]
  a.plot(z[:,1],z[:,[5,4,6][j]],['o-','s--','^-'][i],ms=4,color=C[i],label=f'({al}, {n})')
 a.set(yscale='log',xlabel='Число узлов',title=['P1 к эталону','GMsFEM к P1 своей сетки','GMsFEM к эталону'][j])
 a.grid(alpha=.25,which='both')
 if not j:a.legend(frameon=False,fontsize=8);a.set_ylabel('Ошибка, %')
f.savefig('refine.pdf')
f,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
D=np.loadtxt('modes.dat')
for i,k in enumerate([2,6,12,20]):
 z=D[(D[:,0]==k)&(D[:,1]>0)]
 a=axs[int(i>0)]
 a.plot(z[:,1],z[:,3],['o-','s-','^--','d-.'][i],color=C[i],label=f'$k={k}$',ms=4)
 a.set(xlabel='Число локальных мод',xticks=z[:,1])
 a.grid(alpha=.25);a.legend(frameon=False)
 a.set_ylabel('Ошибка, %')
f.savefig('modes.pdf')
rows=list(csv.DictReader(open('errors.csv')))
names=list(dict.fromkeys(r['method'] for r in rows))[:6]
f,axs=plt.subplots(1,3,figsize=(9,3.2),layout='constrained')
for b,a in zip([2,6,20],axs):
 for i,n in enumerate(names):
  z=np.array([float(r['error_pct']) for r in rows if r['method']==n and int(r['K'])==b]).reshape(-1,128).mean(0)
  a.step(np.sort(z),np.arange(1,129)/128,where='post',label=n,color=(C+['#ae7906','#444444'])[i],ls=['-','-','--','-.',':','--'][i])
 a.set(xscale='log',xlabel='Ошибка, %',title=f'$K={b}$',ylim=(0,1.04))
 a.grid(alpha=.22)
axs[0].set_ylabel('Доля тестовых полей')
f.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=9)
f.savefig('cdf.pdf')
root='../../data/scattering_k0_2'
d=load_dataset(root)
g=np.load(root+'/geometry.npz')
i=d.split_indices()[2][-8]
u=d.u_scat[i]
v=np.load('g2.npy')[-8]
w=PODOperator.load('extra/svd2_11',device='cpu').predict_dataset(d,np.array([i]))[0]
print(d.k0[i],d.theta[i])
f,axs=plt.subplots(2,3,figsize=(8,5),layout='constrained')
for j,arr in enumerate([[u.real,v.real,w.real],[abs(u),abs(v-u),abs(w-u)]]):
 for l,(a,z) in enumerate(zip(axs[j],arr)):
  lim=max(abs(t).max() for t in (arr if not j else arr[1:] if l else [z]))
  im=a.tripcolor(*g['dof_coords'].T,g['triangles'],z,cmap='magma' if j else 'RdBu_r',vmin=0 if j else -lim,vmax=lim,shading='gouraud',rasterized=True)
  a.set(aspect='equal',xticks=[-2,0,2],yticks=[-2,0,2],title=[['P1','GMsFEM II','SNO SVD'],['Модуль поля P1','Ошибка GMsFEM II','Ошибка SNO SVD']][j][l])
  f.colorbar(im,ax=a,shrink=.75)
f.savefig('maps.pdf',dpi=260)
