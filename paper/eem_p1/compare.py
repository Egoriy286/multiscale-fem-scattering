from high import *
from eem.utils.metrics import relative_l2
from eem.fem.model import mass_matrix
from matplotlib.tri import Triangulation
from scipy.sparse import csr_matrix
def interp(m,xy):
 t=Triangulation(*m.coordinates.T,m.triangles)
 x=xy.clip(-2+1e-10,2-1e-10)
 idx=t.get_trifinder()(*x.T)
 assert idx.min()>=0
 ids=m.triangles[idx]
 a,b,c=m.coordinates[ids].transpose(1,0,2)
 w=np.linalg.solve(np.stack([b-a,c-a],axis=2),(x-a)[:,:,None])[:,:,0]
 return csr_matrix((np.column_stack([1-w.sum(1),w]).ravel(),ids.ravel(),np.arange(0,3*len(ids)+1,3)),shape=(len(ids),m.ndofs))
def compare(i):
 h,p=levels[i]
 m=make(h,10,p)
 M=mass_matrix(m.coordinates,m.triangles)
 xy=m.coordinates
 del m
 for j,(a,q) in enumerate(levels[:i]):
  if j+1<i and i<len(levels)-1: continue
  T=interp(make(a,10,q),xy)
  for k in [6,20]:
   U=np.load(f'study/u{h}_{k}.npy')
   V=np.load(f'study/u{a}_{k}.npy')
   print(h,a,k,*100*relative_l2(M,U,(T@V.T).T),flush=True)
if __name__=='__main__':
 for i in range(1,len(levels)): compare(i)
