PAPERS := 01-jet-sheaf-atlas 02-spatial-jit-km 03-bayes-afl 04-levy-curl-transport 05-crown-os-star 06-fep-model-graph 07-compiler-reparam-hmc 08-polished-blackbox-inla 09-stein-sos-moments 10-coalescence-unbiased-hmc 11-speculative-parallel-hmc 12-aegis-amortized-exact 13-single-pass-genbayes 14-psis-hurwitz-concentration 15-cascade 16-sota-posterior-engine 17-epistemic-pfn 18-split-reference-evaluation 19-product-pinsker 20-quantitative-sbc 21-bridge-minimax 22-posterior-batch-selection 23-cascade

.PHONY: all pdf analyze bench clean $(PAPERS) $(addprefix pdf-,$(PAPERS))

all: analyze pdf

pdf: $(addprefix pdf-,$(PAPERS))

pdf-%:
	@echo "=== Compiling $* ==="
	@$(MAKE) -C $* pdf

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
