import subprocess
import sys


def test_importing_fabulous_imports_no_optional_dependency():
    # spec §3: extras are imported only by the adapters that need them
    code = "import sys, fabulous; print(sorted({'torch', 'sbi', 'catboost'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
