#!/usr/bin/env bash
# The gate: lint, format check, spelling, types and fast tests, as CI's gate job runs it.
# Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
ruff check
ruff format --check
codespell
mypy
pytest -q
