from eem.fem.model import load_mesh,material_from_case
from eem.fem.solver import HelmholtzSolver
from eem.gmsfem.multiscale import MultiscaleSolver
import numpy as np
m=load_mesh('mesh0.04.msh',quadrature_order=8)
s=HelmholtzSolver(m)
mat=material_from_case(m)
for k in (2.,6.,12.,20.):
 c=MultiscaleSolver(s,n_coarse=10,max_modes=24,basis_type=2,progress=None)
 u=s.solve(mat,k)
 for r in [0,2,4,8,12,16,20,24]:
  v,info=c.solve(mat,k,modes=r or None,basis='spectral' if r else 'p1')
  print(k,r,info['dofs_coarse'],100*c.error(u,v),flush=True)
