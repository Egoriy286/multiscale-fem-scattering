#!/bin/bash
# Start in the repository root. Generated fields are reused; networks are retrained.
set -eu
py=${PYTHON:-.venv/bin/python}
D=data/fixed_study_v2
"$py" -m eem.fixed_study.data
pids=()
for i in 0 1 2 3 4 5; do
    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$py" -m eem.fixed_study.data "$i" 6 > "$D/gen$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" -m eem.fixed_study.data finalize > "$D/dataset_info.json.log"
device=$("$py" -c 'import torch; print("mps" if torch.backends.mps.is_available() else "cpu")')
for K in 6 20; do
    "$py" -m eem.fixed_study.basis "$K" > "$D/basis$K.log" 2>&1
    "$py" -m eem.fixed_study.fno "$K" > "$D/fno$K.log" 2>&1
    for kind in pod svd; do
        backend=cpu
        if [ "$K" = 20 ]; then backend=$device; fi
        "$py" -m eem.fixed_study.sno "$K" "$kind" "$backend" > "$D/$kind$K.log" 2>&1
    done
done
"$py" -m eem.fixed_study.floors
"$py" -m eem.fixed_study.check > "$D/check.log"
"$py" -m eem.fixed_study.report > "$D/report.log"
"$py" -m eem.fixed_study.export > "$D/export.log"
