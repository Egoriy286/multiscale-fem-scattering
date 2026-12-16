PYTHON ?= python3
SAMPLE_PYTHON ?= .venv/bin/python
EXPERIMENT ?= mscale_fno_100

# Пакет eem: рецепт датасета по умолчанию (см. eem/README.md)
EEM_OUTPUT ?= data/scattering_k0_20
EEM_ARGS ?= --n-frequencies 100 --n-directions 8
EEM_COARSE ?= --n-coarse 10 --max-modes 16 --basis-type 2

.PHONY: docker-build docker-up doctor test pipeline status
docker-build:
	bash scripts/docker.sh compose build dolfinx-complex

docker-up:
	bash scripts/docker.sh compose up -d --wait --wait-timeout 180 dolfinx-complex

doctor:
	$(PYTHON) scripts/pipeline.py doctor --experiment $(EXPERIMENT)

test:
	$(PYTHON) scripts/pipeline.py test --experiment $(EXPERIMENT)

pipeline:
	$(PYTHON) scripts/pipeline.py run --experiment $(EXPERIMENT)

status:
	$(PYTHON) scripts/pipeline.py status --experiment $(EXPERIMENT)

.PHONY: eem-plan eem-data eem-multiscale eem-inspect eem-test eem-notebooks eem-train eem-manual
eem-plan:
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m eem.datasets plan --output $(EEM_OUTPUT) $(EEM_ARGS)

eem-data: docker-up
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m eem.datasets generate --output $(EEM_OUTPUT) $(EEM_ARGS)

eem-multiscale: docker-up
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m eem.datasets multiscale --output $(EEM_OUTPUT) $(EEM_COARSE)

eem-inspect:
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m eem.datasets inspect --output $(EEM_OUTPUT)

eem-test: docker-up
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m unittest discover -s eem/tests -v

eem-train: docker-up
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=1 dolfinx-complex python3 -u -m eem.models train --dataset $(EEM_OUTPUT) --output data/runs/sno_k0_20 --epochs 150

eem-manual: docker-up
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m eem.manual.figures
	cd eem/manual && latexmk -xelatex -interaction=nonstopmode main.tex

eem-notebooks: docker-up
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute --output-dir tmp/eem-notebooks eem/notebooks/fem_check.ipynb
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute --output-dir tmp/eem-notebooks eem/notebooks/dataset_check.ipynb
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute --output-dir tmp/eem-notebooks eem/notebooks/sno_check.ipynb
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute --output-dir tmp/eem-notebooks eem/notebooks/inference.ipynb
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -m nbconvert --to notebook --execute --output-dir tmp/eem-notebooks eem/multiscale-sno/multiscale_sno.ipynb

.PHONY: sample-data sample-study sample-status
sample-data: docker-up
	bash scripts/docker.sh compose exec -T dolfinx-complex python3 -u -m experiments.multiscale_sample_study.run prepare

sample-study: sample-data
	OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $(SAMPLE_PYTHON) -u -m experiments.multiscale_sample_study.run all
	OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $(SAMPLE_PYTHON) -m experiments.multiscale_sample_study.audit
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -m experiments.multiscale_sample_study.label_audit
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -m experiments.multiscale_sample_study.baselines
	$(SAMPLE_PYTHON) -m experiments.multiscale_sample_study.run report

sample-status:
	$(SAMPLE_PYTHON) -m experiments.multiscale_sample_study.run status

.PHONY: highk-reference highk-data highk-train highk-baselines highk-verify highk-report highk-study highk-status
highk-reference: docker-up
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m experiments.highk_svd_gmsfem.highorder --stage reference

highk-data: highk-reference
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m experiments.highk_svd_gmsfem.run prepare

highk-train:
	VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $(SAMPLE_PYTHON) -u -m experiments.highk_svd_gmsfem.run train

.PHONY: highk-gms-refinement
highk-gms-refinement:
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m experiments.highk_svd_gmsfem.gms_refinement --root experiments/highk_svd_gmsfem

highk-baselines:
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m experiments.highk_svd_gmsfem.run baselines

highk-verify:
	VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $(SAMPLE_PYTHON) -m experiments.highk_svd_gmsfem.run verify
	bash scripts/docker.sh compose exec -T -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 dolfinx-complex python3 -u -m experiments.highk_svd_gmsfem.run audit-labels

highk-report:
	$(SAMPLE_PYTHON) -m experiments.highk_svd_gmsfem.run report

highk-study:
	$(MAKE) highk-data
	$(MAKE) highk-gms-refinement
	$(MAKE) highk-train
	$(MAKE) highk-baselines
	$(MAKE) highk-verify
	$(MAKE) highk-report

highk-status:
	$(SAMPLE_PYTHON) -m experiments.highk_svd_gmsfem.run status
