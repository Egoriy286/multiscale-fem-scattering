from high import *
import eem.gmsfem.multiscale as ms
from scipy.sparse.linalg import splu
from eem.fem.model import contrast_rhs
from eem.utils.metrics import relative_l2
def test(n,h,p,rs,ks):
 m=make(h,n,p)
 s=HelmholtzSolver(m,max_factors=1)
 mat=material_from_case(m)
 print('mesh',n,h,m.ndofs,flush=True)
 for k in ks:
  u=s.solve_directions(mat,k,angles)
  F=np.array([contrast_rhs(m,mat,k,(np.cos(t),np.sin(t))) for t in angles]).T
  A=s.matrices(mat).operator(k)
  space=ms.build_coarse_space(m,mat,k,n_coarse=n,max_modes=max(rs),basis_type=2,progress=None)
  for r in rs:
   P=space.prolongation(r).real
   P.eliminate_zeros()
   B=(P.T@(A@P)).tocsc()
   rhs=P.T@F
   y=splu(B).solve(rhs)
   v=(P@y).T
   e=100*relative_l2(s.mass,u,v)
   print('row',n,h,p,m.ndofs,k,r,P.shape[1],*e,np.linalg.norm(B@y-rhs)/np.linalg.norm(rhs),flush=True)
if __name__=='__main__':
 n=int(sys.argv[1])
 test(n,.02,32,{10:[16,24,32,40],20:[4,8,12,16,20],40:[3,5,8,10]}[n],[6,20])
