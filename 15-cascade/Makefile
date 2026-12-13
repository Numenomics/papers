.PHONY: all pdf html analyze bench test clean

all: pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

html:
	typst compile --features html --format html --root .. manuscript/main.typ manuscript/main.html

analyze:
	@true

bench:
	@true

test:
	@true

clean:
	rm -f manuscript/main.pdf manuscript/main.html
