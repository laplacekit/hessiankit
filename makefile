# Everything runs through uv, so the tools come from the project's venv.
# Quarto too: the `quarto-cli` package in the docs group ships the binary.
UV ?= uv run
QUARTO ?= $(UV) --group docs quarto
export QUARTO_PYTHON ?= $(CURDIR)/.venv/bin/python

TESTS ?= tests
ARGS ?=
# Port for `make docs-serve`; override with `make docs-serve PORT=...`.
PORT ?= 4200

.PHONY: sync test lint fix typecheck check docs-reference docs docs-full docs-serve docs-pages clean

sync:
	uv sync --group docs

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

# The docs kernels run docs/ipython/profile_default/startup/ first, which sets the figures'
# font to the Inter Display shipped in docs/assets/fonts.
docs-reference docs docs-serve: export IPYTHONDIR = $(CURDIR)/docs/ipython

docs-reference:
	$(UV) --group docs python docs/quartodoc_build.py build --config docs/_quarto.yml

# Shiki, for the post-render highlighting step, pinned by docs/package-lock.json.
docs/node_modules/.package-lock.json: docs/package-lock.json
	npm ci --prefix docs --no-audit --no-fund

# Pages are frozen (`freeze: auto` in docs/_quarto.yml): a page re-executes only
# when its source changed; the others reuse their outputs in docs/_freeze/.
docs: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) render docs
	$(UV) --group docs python docs/llms_txt.py

# Drops the frozen outputs, so every page re-executes.
docs-full:
	rm -rf docs/_freeze
	$(MAKE) docs

# Cloudflare's build (`make docs-pages`, then `npx wrangler deploy`). The pages render from
# docs/_freeze/, so nothing executes and only the docs group is installed. It skips torch,
# which peft (for the use-case pages) pulls in: over a gigabyte that nothing here imports.
# It gets its own venv, so a local run leaves .venv alone.
docs-pages: export UV_PROJECT_ENVIRONMENT = $(CURDIR)/.venv-docs
docs-pages:
	uv sync --only-group docs --no-install-project --no-install-package torch
	PYTHONPATH=src $(MAKE) docs UV="uv run --no-sync" QUARTO_PYTHON=$(CURDIR)/.venv-docs/bin/python

# Live preview with reload, at http://localhost:$(PORT).
docs-serve: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) preview docs --port $(PORT)

clean:
	rm -rf docs/_site docs/reference docs/objects.json docs/.quarto docs/node_modules .pytest_cache .ruff_cache
