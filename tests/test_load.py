import json
import subprocess
import sys

import pytest

from profiler import record as recorder
from profiler.load import load, read, read_clock
from profiler.metrics import METRICS
from profiler.report import as_text


def clock(tmp_path, *rows):
    (tmp_path / "clock.csv").write_text("\n".join(rows))
    return read_clock(tmp_path)


def test_clock_without_a_power_meter(tmp_path):
    # Many laptop GPUs cannot say how much power they use.
    [row] = clock(tmp_path, "1200, 1500, [N/A], 0x0000000000000000")
    assert row["mhz"] == 1200 and row["watts"] is None


@pytest.mark.parametrize("bits, cause", [(0x04, "power"), (0x08, "hardware"), (0x48, "temperature"),
                                         (0x88, "power"), (0x00, None)])
def test_the_most_exact_cause_is_named(tmp_path, bits, cause):
    # The GPU sets 0x08 together with 0x40 or 0x80, which say more.
    assert clock(tmp_path, f"900, 1500, 70.1, {bits:#x}")[0]["cause"] == cause


def test_a_new_recording_replaces_a_compressed_one(tmp_path, monkeypatch):
    import gzip
    with gzip.open(tmp_path / "trace.1.jsonl.gz", "wt") as file:
        file.write("\n".join(json.dumps({"type": "old", "n": i ** 9}) for i in range(500)))
    monkeypatch.setattr(recorder, "LIBRARY", tmp_path)
    program = ("import os; open(os.environ['PROFILER_OUT'] + '.2.jsonl', 'w')"
               ".write('{\"type\": \"new\"}\\n')")
    monkeypatch.setattr(recorder, "CLOCK_QUERY", ["no-such-program"])
    recorder.record([sys.executable, "-c", program], tmp_path, ["trace"])
    assert [line["type"] for line in read(tmp_path, "trace")] == ["new"]


def write(folder, mode, *lines):
    (folder / f"{mode}.1.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


KERNEL = {"type": "kernel", "name": "add(float*)", "start": 0, "end": 1000, "grid": [4, 1, 1],
          "block": [256, 1, 1], "registers": 8}


def test_the_report_says_what_could_not_be_measured(tmp_path):
    write(tmp_path, "trace", KERNEL, {"type": "lost", "records": 40})
    write(tmp_path, "counters", {"type": "missing", "metric": METRICS["memory_busy"]})
    write(tmp_path, "samples", {"type": "sampling", "dropped": 2})
    text = as_text(load(tmp_path))
    assert "Missing: memory_busy." in text
    assert "no room for 42 of them" in text


def test_a_complete_recording_has_no_such_notes(tmp_path):
    write(tmp_path, "trace", KERNEL)
    write(tmp_path, "samples", {"type": "sampling", "dropped": 0})
    assert "Note:" not in as_text(load(tmp_path))


def test_without_a_trace_there_is_nothing_to_show(tmp_path):
    write(tmp_path, "counters", {"type": "counting", "passes": 45})
    with pytest.raises(SystemExit, match="trace"):
        load(tmp_path)
