import numpy as np
from eem.datasets import load_dataset
from eem.fem.model import load_mesh,material_from_case
from eem.fem.solver import HelmholtzSolver
for b in (2,6,20):
 p=f'../../data/scattering_k0_{b}'
 d=load_dataset(p)
 m=load_mesh(p+'/etal.msh',quadrature_order=8)
 s=HelmholtzSolver(m)
 mat=material_from_case(m)
 idx=d.split_indices()[2]
 for i in idx[[0,64,-1]]:
  t=d.theta[i]
  u=s.solve(mat,d.k0[i],(np.cos(t),np.sin(t)))
  print(b,i,s.mass.shape,np.linalg.norm(u-d.u_scat[i])/np.linalg.norm(u))
  assert np.allclose(u,d.u_scat[i])
