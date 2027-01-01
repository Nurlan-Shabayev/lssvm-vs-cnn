.PHONY: install small compare quick test lint all

install:
	pip install -e ".[dev]"

small:
	python -m lssvm.small

compare:
	python -m lssvm.compare

quick:
	python -m lssvm.compare --sizes 1000 5000

all: small compare

test:
	pytest -q

lint:
	ruff check .
