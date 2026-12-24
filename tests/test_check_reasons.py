import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from check_reasons import expected_reasons


def test_every_unseen_kernel_has_an_expected_reason():
    source = (ROOT / "examples/unseen.cu").read_text()
    kernels = re.findall(r"^__global__ void (\w+)", source, re.M)
    assert list(expected_reasons(source)) == kernels


def test_expected_reasons_are_ones_the_profiler_can_give():
    rules = (ROOT / "profiler/explain.py").read_text()
    source = (ROOT / "examples/unseen.cu").read_text()
    for reason in expected_reasons(source).values():
        assert reason.split(":")[0] in rules
