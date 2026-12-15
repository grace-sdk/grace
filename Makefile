.PHONY: dev dev-pl dev-example dev-all test test-pl test-example lint typecheck build version release clean

# ── Install ────────────────────────────────────────────────────────────────────

dev:
	pip install -e ".[dev]"

dev-pl:
	pip install -e ".[dev,pl]"

dev-example:
	pip install -e ".[dev,llm]"

dev-all:
	pip install -e ".[dev,pl,llm]"

# ── Test ───────────────────────────────────────────────────────────────────────

test:
	python -m pytest tests/ --ignore=tests/pl/

test-pl:
	python -m pytest tests/pl/

test-example:
	python -m pytest examples/moral_machine/tests/

# ── Lint / typecheck ──────────────────────────────────────────────────────────

lint:
	ruff check src/ examples/ tests/
	ruff format --check src/ examples/ tests/

typecheck:
	mypy src/grace

# ── Packaging / release ───────────────────────────────────────────────────────
# Version is derived from the git tag via hatch-vcs — no version lives in any
# file. `make build` produces the wheel (the example ships inside it).

build:
	python -m build .

version:
	@git describe --tags --always --dirty

release:
ifndef VERSION
	$(error usage: make release VERSION=X.Y.Z)
endif
	git tag -a v$(VERSION) -m "Release $(VERSION)"
	git push origin v$(VERSION)


# ── Clean ──────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/
	rm -f src/grace/_version.py
