.PHONY: all pdf html analyze verify audit clean

all: analyze
	$(MAKE) pdf

# Uses the typst CLI if present, otherwise the Python binding through uv.
pdf:
	@if command -v typst >/dev/null 2>&1; then \
	  typst compile --root .. manuscript/main.typ manuscript/main.pdf; \
	else \
	  cd .. && uv run -q --with typst python -c "import typst; typst.compile('22-posterior-batch-selection/manuscript/main.typ', output='22-posterior-batch-selection/manuscript/main.pdf', root='.')"; \
	fi

html:
	cd .. && uv run -q --with typst python -c "import typst; typst.compile('22-posterior-batch-selection/manuscript/main.typ', output='22-posterior-batch-selection/manuscript/main.html', root='.', format='html')"

analyze:
	uv run -q --with mpmath python code/python/selection.py
	uv run -q --with numpy --with scipy python code/python/transition.py
	uv run -q --with numpy --with scipy python code/python/logistic_example.py
	Rscript code/R/make_figures.R

verify:
	bash code/checks/run_all.sh
	@! grep -v 'exit 0' results/checks/summary.txt

# Rebuilds the cited Lean modules in the pudding repository (not run for this draft).
audit:
	cd ../../pudding/lean && lake build

clean:
	rm -f manuscript/main.pdf manuscript/main.html
