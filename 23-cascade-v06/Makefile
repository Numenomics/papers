.PHONY: all analyze pdf clean

all: analyze pdf

analyze:
	cd code/R && Rscript generate_figures.R

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

clean:
	rm -f manuscript/main.pdf
