.PHONY: all pdf html analyze bench test clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python "../papers/$(notdir $(CURDIR))/code/python/run_bench.py"

test:
	cd ../../harlequin && uv run python -m pytest "../papers/$(notdir $(CURDIR))/code/python/tests" -v

clean:
	rm -f manuscript/main.pdf manuscript/main.html
