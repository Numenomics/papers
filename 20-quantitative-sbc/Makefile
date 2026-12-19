.PHONY: all pdf check replay curves analyze witnesses clean

PY := python3 -B -W error
UVPY := uv run -q --with numpy --with scipy python -B -W error

all: check replay curves analyze
	$(MAKE) pdf

# Uses the typst CLI if it is installed, else the typst Python package via uv.
pdf:
	if command -v typst >/dev/null 2>&1; then \
	  typst compile --root .. manuscript/main.typ manuscript/main.pdf; \
	else \
	  cd .. && uv run -q --with typst python -c "import typst; typst.compile('20-quantitative-sbc/manuscript/main.typ', output='20-quantitative-sbc/manuscript/main.pdf', root='.')"; \
	fi

# Exact rational checks (standard library only).
check:
	$(PY) code/check_exact.py > results/check_exact.txt
	cd code/lp_contest && $(PY) check.py > ../../results/lp_contest_check.txt

# Retrospective replay of the Cascade archive. Set CASCADE_ARCHIVE to the
# path of methods/04/trials.csv.gz if it is not at the default location.
replay:
	$(PY) code/replay.py > results/replay.txt

curves:
	$(UVPY) code/curves.py > results/curves.txt

analyze:
	Rscript code/R/make_figures.R

# Re-solves the contest LPs in a scratch copy; certificate.json is not touched.
witnesses:
	tmp=$$(mktemp -d) && cp code/lp_contest/*.py $$tmp && \
	  (cd $$tmp && $(UVPY) solve.py > solve.txt && cmp certificate.json $(CURDIR)/code/lp_contest/certificate.json && cat solve.txt) && \
	  rm -rf $$tmp

clean:
	rm -f manuscript/main.pdf
