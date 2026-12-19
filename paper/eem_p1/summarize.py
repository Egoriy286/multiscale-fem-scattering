from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,csv
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
C=['#12578d','#ad4021','#007668','#79409a']
def read(name,key='row'):
 return [list(map(float,l.split()[1:])) for l in Path(name+'.log').read_text().splitlines() if l.startswith(key+' ')]
D=np.loadtxt('compare.log')
for r in D: print('P1',*r[:3],r[3:].mean())
f,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
for a,k in zip(axs,[6,20]):
 z=D[(D[:,0]==.006)&(D[:,2]==k),3:]
 for j,v in enumerate(z.T): a.plot(range(4),v,'o-',color=C[j],label=['0','π/4','π/2','3π/4'][j],ms=4)
 a.set(title=f'$k={k}$',xticks=range(4),xticklabels=['0,04','0,02','0,01','0,008'],xlabel='Шаг сетки',ylabel='Расхождение с P1 (0,006), %')
 a.grid(alpha=.22)
axs[0].legend(ncol=2,fontsize=8,frameon=False)
f.savefig('p1high.pdf')
with open('selection.csv','w') as out:
 w=csv.writer(out);w.writerow(['run','n','h','circle','N','k','m','dim','mean_pct','max_pct','residual','direction_errors_pct'])
 for name in ['tune10','tune20','tune40','hy10','hy20','hy40','blend20','control','validablation','valid.02','valid.01']:
  for r in read(name):
   e=np.array(r[7:-1])
   w.writerow([name,*r[:7],e.mean(),e.max(),r[-1],' '.join(map(str,e))])
   print(name,*map(int,[r[4],r[5],r[6]]),round(e.mean(),5),round(e.max(),5))
f,axs=plt.subplots(1,2,figsize=(8,3),layout='constrained')
for a,k in zip(axs,[6,20]):
 for j,n in enumerate([10,20,40]):
  z=[r for r in read(f'tune{n}') if r[4]==k]
  a.plot([r[5] for r in z],[np.mean(r[7:-1]) for r in z],['o-','s--','^-'][j],color=C[j],label=f'{n} × {n}',ms=4)
 a.set(title=f'$k={k}$',yscale='log',xlabel='Мод на вершину',ylabel='Средняя ошибка, %')
 a.grid(alpha=.22,which='both');a.legend(fontsize=8,frameon=False)
f.savefig('search.pdf')
f,axs=plt.subplots(1,3,figsize=(9,2.8),layout='constrained')
with open('matched.csv','w') as out:
 w=csv.writer(out);w.writerow(['K','k','direction_index','error_pct'])
 raw=list(csv.DictReader(open('errors.csv')))
 for a,b in zip(axs,[2,6,20]):
  z=np.array(read(f'match{b}','err'))[::-1]
  assert len(z)==16
  old=np.array([float(r['error_pct']) for r in raw if int(r['K'])==b and r['method']=='GMsFEM II']).reshape(16,8)
  for r in z:
   for j,e in enumerate(r[2:]): w.writerow([b,r[1],j,e])
  e=z[:,2:]
  print('MATCH',b,e.mean(),np.median(e),e.max())
  for j,Y in enumerate([old,e]):
   a.plot(z[:,1],Y.mean(1),['o-','s-'][j],label=['Type 2','Гибрид'][j],ms=3,color=C[j])
  a.set(title=f'$K={b}$',yscale='log',xlabel='$k$')
  a.grid(alpha=.22,which='both')
axs[0].legend(frameon=False,fontsize=8);axs[0].set_ylabel('Средняя ошибка, %')
f.savefig('hybrid.pdf')
