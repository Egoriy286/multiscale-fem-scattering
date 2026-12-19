from compare import *
from eem.fem.readers import read_gmsh
m=read_gmsh('study/local0.001.msh')
M=mass_matrix(m.coordinates,m.triangles)
u=np.load('study/local0.001.npy')
for a in [.0015,.002]:
 g=read_gmsh(f'study/local{a}.msh')
 T=interp(type('Grid',(),dict(coordinates=g.coordinates,triangles=g.triangles,ndofs=g.nodes)),m.coordinates)
 v=np.load(f'study/local{a}.npy')
 print(a,*100*relative_l2(M,u,(T@v.T).T),flush=True)
