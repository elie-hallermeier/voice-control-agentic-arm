VENV ?= .venv
PYTHON := $(VENV)/bin/python
TURRET := $(VENV)/bin/robot-whisperer

.PHONY: setup run text eval test test-all lint fmt

setup:
	$(PYTHON) -m pip install -e ".[dev]"

run:
	$(TURRET)

text:
	$(TURRET) --text

eval:
	$(TURRET) eval

test:
	$(PYTHON) -m pytest

test-all:
	$(PYTHON) -m pytest -m ""

lint:
	$(PYTHON) -m ruff check --no-cache .
	$(PYTHON) -m ruff format --no-cache --check .
	$(PYTHON) -m mypy

fmt:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .
