.PHONY: all pdf clean

all: pdf

pdf:
	typst compile --root .. manuscript/main.typ manuscript/main.pdf

clean:
	rm -f manuscript/main.pdf
