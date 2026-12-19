#!/bin/bash
set -eu
cd "$(dirname "$0")"
for i in 1 2; do
    pdflatex -halt-on-error -interaction=nonstopmode main.tex > build.log
done
grep -E '^!|Overfull|undefined|Output written' main.log
