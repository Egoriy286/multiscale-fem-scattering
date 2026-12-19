from compare import *
from eem.fem.readers import read_gmsh
m=read_gmsh('study/h0.006_10_128.msh')
M=mass_matrix(m.coordinates,m.triangles)
for h,p in [(.02,32),(.01,64)]:
 T=interp(make(h,20,p),m.coordinates)
 for k in (6,20):
  z=np.load(f'study/hats20_{h}_{k}_12.npz')
  U=np.load(f'study/u0.006_{k}.npy')
  for key in ['u','v']:
   print(h,k,key,*100*relative_l2(M,U,(T@z[key][:4].T).T),flush=True)
