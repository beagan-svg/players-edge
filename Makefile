.PHONY: help install lint typecheck test coverage check

PYTHON ?= python3
SRC := src
TESTS := tests
export PYTHONPATH := $(SRC)

help:
	@echo "Targets:"
	@echo "  install    Create .venv and install the dev toolchain"
	@echo "  lint       Run ruff static checks"
	@echo "  typecheck  Run mypy on the package"
	@echo "  test       Run the deterministic unittest suite"
	@echo "  coverage   Run the suite under coverage and enforce the threshold"
	@echo "  check      Run lint, typecheck, and coverage (the CI gate)"

install:
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && $(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check $(SRC) $(TESTS)

typecheck:
	mypy $(SRC)

test:
	$(PYTHON) -m unittest discover -s $(TESTS) -v

coverage:
	coverage run -m unittest discover -s $(TESTS)
	coverage report -m

check: lint typecheck coverage
