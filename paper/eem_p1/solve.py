import numpy as np
from pathlib import Path
from eem.datasets import load_dataset
from eem.fem.model import MaterialField,load_mesh
from eem.fem.solver import HelmholtzSolver
from eem.gmsfem.multiscale import MultiscaleSolver
for b in (2,6,20):
 root=Path('../../data/scattering_k0_'+str(b))
 d=load_dataset(root)
 mesh=load_mesh(root/'etal.msh',quadrature_order=8)
 c=MultiscaleSolver(HelmholtzSolver(mesh),n_coarse=10,max_modes=16,basis_type=2,progress=None)
 I=d.split_indices()[2]
 out=[]
 for i in I:
  mat=MaterialField(np.asarray(d.alpha_cells[i]),np.asarray(d.n_cells[i]))
  t=d.theta[i]
  u,_=c.solve(mat,float(d.k0[i]),(np.cos(t),np.sin(t)),modes=16,basis='spectral')
  out.append(u)
  if len(out)%8==0: print(b,len(out),flush=True)
 np.save(f'g{b}.npy',out)
