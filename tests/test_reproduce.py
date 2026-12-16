import sys

import nbformat as nb
import psutil
import pytest

from reproduce import compare_csv, run


def test_comparison_excludes_only_latency(tmp_path):
    a, b = [tmp_path / name for name in ("reference.csv", "candidate.csv")]
    a.write_text("method,IoU,ms\nHybrid,0.92,40\n", encoding="utf-8")
    b.write_text("method,IoU,ms\nHybrid,0.92,99\n", encoding="utf-8")
    assert compare_csv(a, b) == 1
    b.write_text("method,IoU,ms\nHybrid,0.93,99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Divergent"):
        compare_csv(a, b)
    assert compare_csv(a, b, atol=0.02) == 1


def test_headless_run_uses_current_environment(tmp_path):
    original = tmp_path / "mini.ipynb"
    source = 'import os, pathlib, sys\nprint(sys.executable)\nprint(pathlib.Path(os.environ["TWINLITHO_OUTPUT"]))\nprint(os.getpid())'
    nb.write(nb.v4.new_notebook(cells=[nb.v4.new_code_cell(source)]), original)
    output = tmp_path / "replay"
    run(original, output)
    note = nb.read(output / "TwinLitho_executed.ipynb", as_version=4)
    lines = "".join(record.text for record in note.cells[0].outputs if record.output_type == "stream")
    assert sys.executable in lines
    assert str(output) in lines
    assert not psutil.pid_exists(int(lines.strip().splitlines()[-1]))
