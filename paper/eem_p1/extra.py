import torch
from pathlib import Path
from eem.datasets import load_dataset
from eem.models import PODOperator,OperatorConfig
torch.set_num_threads(2)
for seed in (11,29):
 for b in (2,6,20):
  d=load_dataset('../../data/scattering_k0_'+str(b))
  for name in ('fourier','svd'):
   target=Path(f'extra/{name}{b}_{seed}')
   if (target/'model.pt').exists(): continue
   cfg=OperatorConfig(rank=24,width=64,depth=4,spectral_modes=24,basis='fourier' if name=='fourier' else 'chebyshev',spatial_basis='svd' if name=='svd' else 'pod',learning_rate=.005,weight_decay=1e-5,epochs=150,batch_size=32,patience=40,seed=seed,device='cpu')
   op=PODOperator.fit(d,cfg,progress=None)
   op.save(target)
   print(target,flush=True)
