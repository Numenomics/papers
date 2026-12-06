.PHONY: all pdf analyze bench clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && uv run --with clarabel python "../papers/$(notdir $(CURDIR))/code/python/run_bench.py"

clean:
	rm -f manuscript/main.pdf
