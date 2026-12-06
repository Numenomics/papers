.PHONY: all pdf html analyze bench test clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html

analyze:
	Rscript code/R/analyze.R

bench:
	cd ../../harlequin && uv run python "../papers/$(notdir $(CURDIR))/code/python/run_experiments.py"

test:
	cd ../../harlequin && uv run pytest "../papers/$(notdir $(CURDIR))/code/python/test_psis_theory.py" -v

clean:
	rm -f manuscript/main.pdf manuscript/main.html
