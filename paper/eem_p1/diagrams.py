import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
mpl.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def start(h):
 global f,a
 f,a=plt.subplots(figsize=(9,h))
 a.set(xlim=(0,10),ylim=(0,h*1.12));a.axis('off')
 f.subplots_adjust(0,0,1,1)
def box(x,y,w,s,c=0):
 color=['#145582','#a34023','#007567','#484b56'][c]
 a.add_patch(FancyBboxPatch((x-w/2,y-.29),w,.58,boxstyle='round,pad=0.02,rounding_size=.07',ec=color,fc=color+'0c'))
 a.text(x,y,s,ha='center',va='center',color=color,fontsize=10)
def line(x,y,u,v):
 a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',color='#414758',lw=1.1,shrinkA=1,shrinkB=1))
start(2.8)
for i,s in enumerate(['Волна\n$k, \\cos θ, \\sin θ$','Кодирование\n$24 × 3$','Подъём\n$24 × 64$','4 блока SNO\n$24 × 64$','Проекция\n$24 × 2$']):
 box(1+2*i,2.68,1.68,s,1 if i==3 else 0)
 if i: line(2*i-.16,2.68,2*i+.16,2.68)
box(.82,1.1,1.38,'Вход $Z$',3)
box(3.16,1.55,2.35,'Спектральный слой',1)
box(3.16,.6,2.35,'Линейный слой',1)
for y in [1.55,.6]:
 line(1.51,1.1,1.98,y);line(4.35,y,4.88,1.1)
box(5.2,1.1,.6,'+',3)
box(6.95,1.1,2.05,'LayerNorm\nGELU',2)
box(8.99,1.1,1.3,'$+ Z$',3)
line(5.5,1.1,5.92,1.1);line(7.98,1.1,8.34,1.1)
a.plot([.82,.82,8.99],[.79,.12,.12],color='#414758',lw=1)
line(8.99,.12,8.99,.79)
f.savefig('layers.pdf')
start(2.5)
box(.82,1.4,1.45,'Признаки\n$x$',3)
for j,y in enumerate([2.38,1.4,.42]):
 box(2.54,y,1.25,['$s_1 x$','$s_j x$','$s_8 x$'][j])
 box(4.55,y,2.1,'4 блока, ширина 8',1)
 line(1.55,1.4,1.9,y);line(3.18,y,3.48,y);line(5.62,y,6.23,1.4)
box(7.02,1.4,1.52,'Сумма\n$Σ_j γ_j c_j$',2)
box(9,1.4,1.75,'POD, ранг 20\n$18\\,905$ узлов')
line(7.8,1.4,8.11,1.4)
f.savefig('branches.pdf')
from eem.fem.model import load_mesh
f,axs=plt.subplots(1,3,figsize=(8,2.8),layout='constrained')
for i,(ax,h) in enumerate(zip(axs,[.04,.08,.02])):
 m=load_mesh(f'mesh{h}.msh')
 ax.tripcolor(*m.coordinates.T,m.triangles,facecolors=(m.cell_tags>1).astype(float),cmap=mpl.colors.ListedColormap(['#f4f7fa','#b64f23']),rasterized=True)
 if i:
  ax.triplot(*m.coordinates.T,m.triangles,color='#174064',lw=.28,rasterized=True)
  ax.set(xlim=(-.4,0),ylim=(.2,.6),title=f'$h={h}$',xticks=[-.4,-.2,0],yticks=[.2,.4,.6])
 else:
  ax.set(title='Крупная сетка',xticks=np.arange(-2,2.1,.4),yticks=np.arange(-2,2.1,.4))
  ax.grid(lw=.45);ax.tick_params(labelsize=6)
  ax.add_patch(plt.Rectangle((-.4,.2),.4,.4,fill=False,lw=1.5))
 ax.set_aspect('equal')
f.savefig('mesh.pdf',dpi=320)
