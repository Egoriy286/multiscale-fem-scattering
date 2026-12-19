from tune import *
from scipy import sparse
def hybrid(n,h,p,rs,ks,ang=angles):
 m=make(h,n,p)
 s=HelmholtzSolver(m,max_factors=1)
 mat=material_from_case(m)
 membership=m.coarse_of_cell(n)
 cells=np.isin(membership,np.unique(membership[m.cell_tags!=1]))
 ids=np.unique(m.triangles[cells])
 I=sparse.csc_matrix((np.ones(len(ids)),(ids,np.arange(len(ids)))),shape=(m.ndofs,len(ids)))
 mask=np.ones(m.ndofs)
 mask[ids]=0
 print('mesh',n,h,m.ndofs,len(ids),flush=True)
 for k in ks:
  u=s.solve_directions(mat,k,ang)
  F=np.array([contrast_rhs(m,mat,k,(np.cos(t),np.sin(t))) for t in ang]).T
  A=s.matrices(mat).operator(k)
  space=ms.build_coarse_space(m,mat,k,n_coarse=n,max_modes=max(rs),basis_type=2,progress=None)
  for r in rs:
   P=(sparse.diags(mask)@space.prolongation(r).real).tocsc()
   P=P[:,np.asarray(P.power(2).sum(axis=0)).ravel()>1e-14]
   P=sparse.hstack([I,P],format='csc')
   P.eliminate_zeros()
   B=(P.T@(A@P)).tocsc()
   rhs=P.T@F
   y=splu(B).solve(rhs)
   v=(P@y).T
   e=100*relative_l2(s.mass,u,v)
   print('row',n,h,p,m.ndofs,k,r,P.shape[1],*e,np.linalg.norm(B@y-rhs)/np.linalg.norm(rhs),flush=True)
   np.savez(f'study/{ms.partition_of_unity.__name__}{n}_{h}_{k}_{r}.npz',u=u,v=v)
if __name__=='__main__':
 n=int(sys.argv[1])
 hybrid(n,.02,32,{10:[8,12,16],20:[6,10,14],40:[4,6,8]}[n],[6,20])
