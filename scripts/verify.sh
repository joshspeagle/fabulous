#!/usr/bin/env bash
# The gate: what CI's lint and fast-test jobs run. Run from anywhere; stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
ruff check .
ruff format --check .
codespell
mypy
pytest -q
