.PHONY: help install lint typecheck test coverage check

PYTHON ?= .venv/bin/python
BOOTSTRAP_PYTHON ?= python3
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
	$(BOOTSTRAP_PYTHON) -m venv .venv
	if command -v uv >/dev/null 2>&1; then \
		uv pip install --python .venv/bin/python -e ".[dev]"; \
	else \
		.venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e ".[dev]"; \
	fi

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
