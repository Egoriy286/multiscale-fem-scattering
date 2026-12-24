#!/bin/bash
set -eu
D=data/fixed_study_v2
py=.venv/bin/python
"$py" - <<'PY'
import numpy as np,time
r=np.load('data/fixed_study_v2/residual.npy',mmap_mode='r')
for _ in range(240):
    if np.isfinite(r[1200:]).all(): break
    time.sleep(5)
else: raise RuntimeError('P1 labels incomplete')
PY
"$py" -m eem.fixed_study.fno 20 > "$D/fno20.log" 2>&1 &
f=$!
"$py" -m eem.fixed_study.basis 20 > "$D/basis20.log" 2>&1
"$py" -m eem.fixed_study.sno 20 pod mps > "$D/pod20.log" 2>&1 &
p=$!
"$py" -m eem.fixed_study.sno 20 svd mps > "$D/svd20.log" 2>&1 &
s=$!
wait "$f"
wait "$p"
wait "$s"
