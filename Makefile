PAPERS := 01-jet-sheaf-atlas 02-spatial-jit-km 03-bayes-afl 04-levy-curl-transport 05-crown-os-star 06-fep-model-graph 07-compiler-reparam-hmc 08-polished-blackbox-inla 09-stein-sos-moments 10-coalescence-unbiased-hmc 11-speculative-parallel-hmc 12-aegis-amortized-exact 13-single-pass-genbayes 14-psis-hurwitz-concentration 15-cascade 16-sota-posterior-engine 17-epistemic-pfn 18-split-reference-evaluation 19-product-pinsker 20-quantitative-sbc 21-bridge-minimax 22-posterior-batch-selection 23-cascade 24-numenomics-methodology-report 25-proof-carrying-ppl 26-spectral-neck-pencils 27-verified-fp64-ppl-kernels

.PHONY: all pdf analyze bench clean $(PAPERS)

all: analyze pdf

pdf:
	@for p in $(PAPERS); do \
		echo "=== Compiling $$p ==="; \
		$(MAKE) -C $$p pdf || exit 1; \
	done

analyze:
	@for p in $(PAPERS); do \
		echo "=== Running R analysis for $$p ==="; \
		$(MAKE) -C $$p analyze || exit 1; \
	done

bench:
	@for p in $(PAPERS); do \
		echo "=== Running local benchmark for $$p ==="; \
		$(MAKE) -C $$p bench || exit 1; \
	done

clean:
	@for p in $(PAPERS); do \
		$(MAKE) -C $$p clean; \
	done
