import importlib.util

# the golden and legacy tests run the inherited lf2i code, which needs the legacy extra;
# xgboost is installed by that extra alone
collect_ignore = [] if importlib.util.find_spec("xgboost") else ["golden", "legacy"]
