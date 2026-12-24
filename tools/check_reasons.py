"""Compares the reasons the profiler found with the ones a source file expects.

In the source, a line "// Expected: Uneven blocks" stands somewhere above each kernel.
Usage: python tools/check_reasons.py RECORDING examples/unseen.cu"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from profiler.explain import explain
from profiler.load import load


def expected_reasons(source):
    return {kernel: reason for reason, kernel in
            re.findall(r"^// Expected: (.+)\n(?:(?!__global__).*\n)*?__global__ void (\w+)", source, re.M)}


def main():
    recording = load(sys.argv[1])
    expected = expected_reasons(Path(sys.argv[2]).read_text())
    kernels = {kernel.name: kernel for kernel in recording.kernels}
    right = 0
    for name, wanted in expected.items():
        reasons = [reason.title for reason in explain(kernels[name], recording)] if name in kernels else ["Not run"]
        hit = reasons[0].startswith(wanted)
        right += hit
        print(f"{'ok ' if hit else 'NO '} {name:<20} {reasons[0]}")
        if not hit:
            also = any(reason.startswith(wanted) for reason in reasons[1:])
            print(f"{'':<24} expected: {wanted}{', which it lists further down' if also else ''}")
    print(f"\n{right} of {len(expected)} right")


if __name__ == "__main__":
    main()
