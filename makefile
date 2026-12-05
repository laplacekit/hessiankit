# Everything runs through uv, so the tools come from the project's venv.
UV ?= uv run

TESTS ?= tests
ARGS ?=

.PHONY: sync test lint fix typecheck check

sync:
	uv sync

# Examples:
#   make test
#   make test TESTS=tests/test_package.py ARGS='-k public'
test:
	$(UV) pytest $(TESTS) -q $(ARGS)

lint:
	$(UV) ruff check
	$(UV) ruff format --check

# Fix lint warnings, then format (order matters).
fix:
	-$(UV) ruff check --fix
	$(UV) ruff format

typecheck:
	$(UV) ty check

# The same gate CI runs.
check: lint typecheck test
