.PHONY: all pdf html clean

all: pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --root .. --features html manuscript/main.typ manuscript/main.html

clean:
	rm -f manuscript/main.pdf manuscript/main.html
