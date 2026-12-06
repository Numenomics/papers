.PHONY: all pdf analyze bench hier sota clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_bench.py"

hier:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_hier_fuzz.py"

sota:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_sota_posteriordb.py"

clean:
	rm -f manuscript/main.pdf
