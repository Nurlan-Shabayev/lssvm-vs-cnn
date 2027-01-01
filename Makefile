.PHONY: install small compare quick denoise m5000 test lint all

install:
	pip install -e ".[dev]"

small:
	python -m lssvm.small

compare:
	python -m lssvm.compare

quick:
	python -m lssvm.compare --sizes 1000 5000

denoise:
	python -m lssvm.denoise

m5000:
	python -m lssvm.compare --sizes 60000 --m 5000 --tag m5000 --no-ablation

all: small compare denoise

test:
	pytest -q

lint:
	ruff check .
