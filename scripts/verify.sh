#!/usr/bin/env bash
# The gate: lint, format check, spelling, types and fast tests, the commands of CI's lint
# and tests jobs. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
ruff check
ruff format --check
codespell
mypy
pytest -q --cov=fabulous --cov-report=term-missing:skip-covered --cov-fail-under=90
