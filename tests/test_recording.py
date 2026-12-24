"""Explains real recordings from a Tesla T4: examples/slow.cu and unseen.cu. No GPU needed."""
from pathlib import Path

import pytest

from profiler.explain import explain, waiting
from profiler.load import load
from profiler.report import as_page, as_text, compare
from profiler.timeline import timeline
from tools.check_reasons import expected_reasons

DATA = Path(__file__).parent / "data"

# Why each kernel was written to be slow.
KNOWN = {
    "memory_speed": "Limited by the speed of the GPU's memory",
    "scattered_reads": "Scattered memory access",
    "arithmetic": "Limited by calculating: float",
    "double_precision": "Limited by calculating: double precision",
    "different_paths": "Threads of a warp do different things",
    "few_threads": "Too few blocks",
    "uneven_blocks": "Uneven blocks",
    "one_counter": "Atomic operations on one address",
    "many_barriers": "Threads wait for each other",
    "small_loads": "Many small loads",
    "big_local_array": "Out of registers",
    "tiny": "Too short",
}


@pytest.fixture(scope="module")
def recording():
    return load(DATA / "slow_t4")


@pytest.mark.parametrize("name", KNOWN)
def test_finds_the_known_reason(recording, name):
    kernel = next(kernel for kernel in recording.kernels if kernel.name == name)
    assert explain(kernel, recording)[0].title.startswith(KNOWN[name])


def test_every_kernel_is_covered(recording):
    assert {kernel.name for kernel in recording.kernels} == set(KNOWN)


def test_shares_add_up(recording):
    line = timeline(recording)
    assert line.busy + sum(line.idle.values()) == pytest.approx(line.total)
    for kernel in recording.kernels:
        assert sum(waiting(kernel).values()) == pytest.approx(1)


def test_reports_name_every_kernel(recording):
    text, page = as_text(recording), as_page(recording, "slow <test>")
    for name in KNOWN:
        assert name in text and name in page
    assert "slow &lt;test&gt;" in page and "<test>" not in page
    assert "atomicAdd" in page                      # the source line of one_counter


def test_compare_with_itself(recording):
    rows = compare(recording, recording).splitlines()[1:]
    assert len(rows) == len(KNOWN) and all(" 1.0x" in row for row in rows)


def test_unseen_kernels():
    """The README says 14 of 15, and which one is wrong."""
    source = Path(__file__).parents[1] / "examples" / "unseen.cu"
    expected = expected_reasons(source.read_text())
    recording = load(DATA / "unseen_t4")
    wrong = [kernel.name for kernel in recording.kernels
             if not explain(kernel, recording)[0].title.startswith(expected[kernel.name])]
    assert len(recording.kernels) == 15 and wrong == ["sort_in_blocks"]
