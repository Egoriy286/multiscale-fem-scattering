from high import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from eem.fem.readers import read_gmsh
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42})
f,axs=plt.subplots(1,3,figsize=(8.6,3),layout='constrained')
a=axs[0]
m=make(.02,20,32)
for i in np.unique(m.coarse_of_cell(20)[m.cell_tags!=1]):
 a.add_patch(plt.Rectangle((-2+i%20*.2,-2+i//20*.2),.2,.2,fc='#c1dcef',ec='#447799',lw=.4))
for x,y,r,_ in geo.inclusion_circles():
 a.add_patch(plt.Circle((x,y),r,color='#af451c'))
a.set(aspect='equal',xlim=(-1.2,1.2),ylim=(-1.2,1.2),title='Ячейки с узлами P1')
for ax,path,t in zip(axs[1:],['h0.008_10_96','local0.001'],['Фоновая сетка','Локальное сгущение']):
 g=read_gmsh('study/'+path+'.msh')
 ids=np.max(np.abs(g.coordinates[g.triangles[:,0]]-[.46,.86]),axis=1)<.065
 tri=g.triangles[ids]
 ax.tripcolor(*g.coordinates.T,tri,facecolors=(g.cell_tags[ids]>1).astype(float),cmap=mpl.colors.ListedColormap(['#f0f7ff','#efab80']),rasterized=True)
 ax.triplot(*g.coordinates.T,tri,color='#173c56',lw=.22,rasterized=True)
 ax.set(xlim=(.42,.50),ylim=(.82,.9),aspect='equal',title=t,xticks=[.42,.46,.5],yticks=[.82,.86,.90])
f.savefig('zones.pdf',dpi=320)
