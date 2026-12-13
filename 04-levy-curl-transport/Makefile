.PHONY: all pdf analyze bench stress external clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_bench.py"

stress:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_stress_suite.py"

external:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_sota_posteriordb.py"

clean:
	rm -f manuscript/main.pdf
