from high import *
def focused(a):
 src=Path(geo.__file__).parent/'geo'
 folder=(Path('study')/f'local{a}').resolve()
 folder.mkdir(exist_ok=True)
 text=(src/'scattering.geo').read_text().replace('Mesh.MeshSizeExtendFromBoundary = 1','Mesh.MeshSizeExtendFromBoundary = 0')
 for j,(x,y,r,_) in enumerate(geo.inclusion_circles(),1):
  text+=f'\nField[{j}] = Ball;\n'
  for key,val in dict(XCenter=x,YCenter=y,Radius=r+.003,VIn=a,VOut=.008,Thickness=.024).items():
   text+=f'Field[{j}].{key} = {val};\n'
 text+='Field[25] = Min;\nField[25].FieldsList = {'+','.join(map(str,range(1,25)))+'};\nBackground Field = 25;\n'
 (folder/'scattering.geo').write_text(text)
 geo._GEO_DIR=folder
 path=Path(f'study/local{a}.msh')
 geo.generate_mesh(path,h=.008,n_coarse=10)
 return load_mesh(path,quadrature_order=4)
if __name__=='__main__':
 a=float(sys.argv[1])
 m=focused(a)
 print(a,m.ndofs,flush=True)
 s=HelmholtzSolver(m,max_factors=1)
 u=s.solve_directions(material_from_case(m),20,angles)
 print(s.diagnostics,flush=True)
 np.save(f'study/local{a}.npy',u)
