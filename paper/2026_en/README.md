# English version of the extended article

The LaTeX sources `main.tex` and `results.tex` correspond to the Russian article in `../2026_ru`. The component and mesh results are stored as CSV files in that directory.

Build the PDF from this directory with:

    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex

The English figures are included. To regenerate them from the repository root with the project environment and existing `data/fixed_study` data and weights:

    .venv/bin/python paper/2026_en/build_architecture_en.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python paper/2026_en/build_figures_en.py
