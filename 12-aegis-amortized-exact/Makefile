.PHONY: all pdf html analyze bench test clean

PYTHON ?= python3

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html

analyze:
	Rscript code/R/analyze.R

bench:
	colab run --gpu T4 --timeout 0 code/python/bench_gpu_exp1.py > results/exp1_colab.log 2>&1
	colab run --gpu T4 --timeout 0 code/python/bench_gpu_exp2.py > results/exp2_colab.log 2>&1
	$(PYTHON) code/python/parse_gpu_results.py

test:
	$(PYTHON) -m pytest -q code/python/tests

clean:
	rm -f manuscript/main.pdf manuscript/main.html Rplots.pdf
