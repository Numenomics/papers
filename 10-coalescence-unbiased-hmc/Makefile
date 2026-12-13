.PHONY: all pdf analyze bench matched test clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_bench.py"

clean:
	rm -f manuscript/main.pdf

matched:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_tier2_unconfounded.py"

test:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/test_unbiased_hmc.py"
