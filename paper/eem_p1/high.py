from pathlib import Path
import numpy as np,sys
import gmsfem.geometry as geo
from eem.fem.model import load_mesh,material_from_case
from eem.fem.solver import HelmholtzSolver
def make(h,n=10,p=32):
 root=Path('study')
 path=root/f'h{h}_{n}_{p}.msh'
 if not path.exists():
  src=Path(geo.__file__).parent/'geo'
  folder=(root/f'geo{p}').resolve()
  folder.mkdir(exist_ok=True)
  (folder/'scattering.geo').write_text((src/'scattering.geo').read_text().replace('= 32;',f'= {p};').replace('0.02/32',f'0.02/{p}'))
  geo._GEO_DIR=folder
  geo.generate_mesh(path,h=h,n_coarse=n)
 return load_mesh(path,quadrature_order=5)
levels=[(.04,32),(.02,32),(.01,64),(.008,96),(.006,128)]
angles=np.arange(4)*np.pi/4
if __name__=='__main__':
 h,p=levels[int(sys.argv[1])]
 m=make(h,10,p)
 print(h,p,m.ndofs,flush=True)
 s=HelmholtzSolver(m,max_factors=1)
 mat=material_from_case(m)
 for k in [6,20]:
  s._factors.clear()
  u=s.solve_directions(mat,k,angles)
  print(k,s.diagnostics,flush=True)
  np.save(f'study/u{h}_{k}.npy',u)
