from blend import *
from eem.datasets import load_dataset
from pathlib import Path
def run(b):
 ms.partition_of_unity=hats
 d=load_dataset(f'../../data/scattering_k0_{b}')
 for i in d.split_indices()[2][::-8]:
  j=np.flatnonzero(d.k0==d.k0[i])
  k=float(d.k0[i])
  hybrid(10,.04,32,[20],[k],d.theta[j])
  path=Path(f'study/hats10_0.04_{k}_20.npz')
  z=np.load(path)
  u=d.u_scat[j]
  assert np.allclose(z['u'],u,atol=1e-7)
  print('err',b,k,*100*d.relative_l2(u,z['v']),flush=True)
if __name__=='__main__': run(int(sys.argv[1]))
