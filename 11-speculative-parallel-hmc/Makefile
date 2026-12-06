.PHONY: all pdf analyze bench test clean

all: analyze pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

analyze:
	Rscript code/R/analyze.R

bench:
	../shared/colab/run_colab_bench.sh code/python/bench_colab_gpu.py results/colab_t4_run.log --gpu T4 --timeout 0

test:
	cd ../../harlequin && uv run pytest "../papers/$(notdir $(CURDIR))/code/python/test_speculative_hmc.py" -v

clean:
	rm -f manuscript/main.pdf
