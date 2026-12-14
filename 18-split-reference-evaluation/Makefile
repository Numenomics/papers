.PHONY: all pdf analyze verify audit clean

all: analyze
	$(MAKE) pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/make_figures.R

verify:
	python3 code/verify.py

audit:
	cd ../../pudding/lean && lake build $$(awk '/^import / {print $$2}' ../../papers/18-split-reference-evaluation/code/Audit.lean)
	cd ../../pudding/lean && lake env lean ../../papers/18-split-reference-evaluation/code/Audit.lean

clean:
	rm -f manuscript/main.pdf
