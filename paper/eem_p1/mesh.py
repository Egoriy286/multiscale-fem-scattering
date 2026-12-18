from eem.fem.readers import build_mesh
from eem.fem.model import MaterialField,load_mesh,mass_matrix
from eem.fem.solver import HelmholtzSolver
from eem.gmsfem.multiscale import MultiscaleSolver
import numpy as np, matplotlib.tri as tri
from pathlib import Path
def err(v,u,M):
 norm=lambda z: np.vdot(z,M@z).real**.5
 return 100*norm(v-u)/norm(u)
def sample(t,u):
 def part(y): return tri.LinearTriInterpolator(t,y)(*xy.T).filled(np.nan)
 return part(u.real)+1j*part(u.imag)
for h in (.02,.03,.04,.06,.08):
 p=Path(f'mesh{h}.msh')
 build_mesh(p,h=h,n_coarse=10)
 m=load_mesh(p,quadrature_order=8)
 print(h,m.ndofs,flush=True)
 t=tri.Triangulation(*m.coordinates.T,m.triangles)
 M=mass_matrix(m.coordinates,m.triangles)
 s=HelmholtzSolver(m)
 c=MultiscaleSolver(s,n_coarse=10,max_modes=16,basis_type=2,progress=None)
 if h==.02:
  xy=m.coordinates.clip(-2+1e-10,2-1e-10)
  Mr=M
  ref={}
 for a,n in [(0.8,2.),(.5,5.),(.2,10.)]:
  mat=MaterialField(np.where(m.cell_tags==1,1.,a),np.where(m.cell_tags==1,1.,n))
  u=s.solve(mat,2.)
  if h==.02: ref[a]=u
  v,_=c.solve(mat,2.,(1.,0.),modes=16,basis='spectral')
  print('DATA',h,m.ndofs,a,n,err(v,u,M),err(sample(t,u),ref[a],Mr) if h!=.02 else 0,err(sample(t,v),ref[a],Mr),flush=True)
