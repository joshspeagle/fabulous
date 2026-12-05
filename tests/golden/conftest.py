import numpy as np
import pytest

from . import cases


@pytest.fixture(scope="module")
def recorded():
    with np.load(cases.OUTPUTS) as data:
        return {name: data[name] for name in data.files}


@pytest.fixture(scope="module")
def data():
    return cases.inputs()
