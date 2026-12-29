#!/usr/bin/env bash
# The gate: lint, format check, spelling, types and fast tests, the commands of CI's lint
# and tests jobs. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
ruff check
ruff format --check
# the tracked files only: generated files are not ours to spell
git ls-files -z | xargs -0 codespell
mypy
# every changelog fragment has a known type
towncrier build --draft --version 0 > /dev/null
pytest -q --cov
