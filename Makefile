# Makefile - metricmind
PY   ?= python3
VENV ?= .venv
BIN  := $(VENV)/bin

.PHONY: install test lint data data-small clean help

install: ; $(PY) -m venv $(VENV) && $(BIN)/pip install -U pip && $(BIN)/pip install -e ".[dev]"
test: ; $(BIN)/pytest
lint: ; $(BIN)/ruff check src tests
data: ; $(BIN)/metricmind data generate --scale 1.0
data-small: ; $(BIN)/metricmind data generate --scale 0.25
clean: ; rm -rf var .pytest_cache .ruff_cache build dist src/*.egg-info

help: ; @printf '%s\n' 'make install     create .venv and install (editable, with dev tools)' 'make test        run the tests' 'make data        generate the full synthetic warehouse (var/warehouse.duckdb)' 'make data-small  generate a quarter-size warehouse (fast)' 'make lint        ruff' 'make clean'
