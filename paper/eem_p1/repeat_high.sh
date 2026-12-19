#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=../.. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source ../../.venv/bin/activate
mkdir -p study
for i in 0 1 2 3 4; do python high.py "$i"; done > high.log
python compare.py > compare.log
for a in .002 .0015; do python local.py "$a"; done > local.log
python focus_compare.py > focus.log
python local.py .001 > last.log
python last.py >> last.log
for n in 10 20 40; do
 python tune.py "$n" > "tune$n.log"
 python hybrid.py "$n" > "hy$n.log"
done
python blend.py 20 > blend20.log
python -c 'from hybrid import hybrid; hybrid(20,.02,32,[12],[6,20])' > control.log
for h in ablation .02 .01; do python validate_high.py "$h" > "valid$h.log"; done
python total.py > total.log
for b in 20 6 2; do python matched.py "$b" > "match$b.log"; done
python summarize.py > summary.log
python zones.py
