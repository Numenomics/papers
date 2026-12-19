.PHONY: all pdf analyze figures verify clean

# Run from this directory. Python needs NumPy and SciPy; R needs ggplot2 and scales.
PYTHON ?= python3

all: analyze
	$(MAKE) pdf

# Typst from the system if available, otherwise through uv (no system install needed).
pdf:
	if command -v typst >/dev/null 2>&1; then \
		typst compile --root .. manuscript/main.typ manuscript/main.pdf; \
	else \
		cd .. && uv run -q --with typst python -c "import typst; typst.compile('21-bridge-minimax/manuscript/main.typ', output='21-bridge-minimax/manuscript/main.pdf', root='.')"; \
	fi

verify:
	$(PYTHON) code/verify_constants.py

analyze: verify
	$(PYTHON) code/coin_vs_coordinate.py
	$(PYTHON) code/minimax_curve.py
	$(PYTHON) code/unequal_cost.py
	$(MAKE) figures

figures:
	Rscript code/R/make_figures.R

clean:
	rm -f manuscript/main.pdf
