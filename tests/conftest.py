import importlib.util

# the legacy tests and the golden tests of the legacy code run the inherited lf2i code,
# which needs the legacy extra; xgboost is installed by that extra alone
LEGACY = ["legacy", "golden/test_golden.py"]
collect_ignore = [] if importlib.util.find_spec("xgboost") else LEGACY
