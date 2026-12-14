.PHONY: all pdf html analyze bench test clean

all: pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html

analyze:
	python3 summarize.py

bench:
	@test -f ../../apin/scripts/run_pfn_ppd_sota.py || (echo "Sibling apin repository required at ../../apin to re-run live benchmarks; committed archive is results/benchmark_10families.json" >&2; exit 1)
	OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 ../../apin/scripts/run_pfn_ppd_sota.py --out results/benchmark_10families.json

test:
	PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s . -p "test_*.py"

clean:
	rm -f manuscript/main.pdf manuscript/main.html
	rm -rf __pycache__
