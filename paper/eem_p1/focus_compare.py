from compare import *
from eem.fem.readers import read_gmsh
m=read_gmsh('study/local0.0015.msh')
M=mass_matrix(m.coordinates,m.triangles)
u=np.load('study/local0.0015.npy')
for name in ['local0.002','h0.008_10_96','h0.006_10_128']:
 a=read_gmsh('study/'+name+'.msh')
 T=interp(type('Grid',(),dict(coordinates=a.coordinates,triangles=a.triangles,ndofs=a.nodes)),m.coordinates)
 v=np.load('study/'+(name if name.startswith('local') else 'u'+name[1:].split('_')[0]+'_20')+'.npy')
 print(name,a.nodes,*100*relative_l2(M,u,(T@v.T).T),flush=True)
