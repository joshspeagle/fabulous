import importlib.resources
import subprocess
import sys


def test_importing_fabulous_imports_neither_pytorch_nor_an_extra():
    # spec §3: PyTorch is imported on first use, and extras only by the code that needs
    # them
    code = "import sys, fabulous; print(sorted({'torch', 'sbi', 'catboost'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_package_ships_the_marker_of_its_types():
    # PEP 561: without it, type checkers ignore the installed package's annotations
    assert importlib.resources.files("fabulous").joinpath("py.typed").is_file()
