import importlib.util

# the golden and legacy tests run the inherited lf2i code, which needs the legacy extra
collect_ignore = [] if importlib.util.find_spec("torch") else ["golden", "legacy"]
