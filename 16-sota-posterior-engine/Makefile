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
	PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s . -p "test_*.py"

clean:
	rm -f manuscript/main.pdf manuscript/main.html
	rm -rf __pycache__
