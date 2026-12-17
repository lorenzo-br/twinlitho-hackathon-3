import sys

import nbformat as nb
import psutil
import pytest

from reproduce import check_json_values, compare_csv, run
from twinlitho_hackathon import has_dual_openmp


def test_comparison_excludes_only_latency(tmp_path):
    a, b = [tmp_path / name for name in ("reference.csv", "candidate.csv")]
    a.write_text("method,IoU,ms\nHybrid,0.92,40\n", encoding="utf-8")
    b.write_text("method,IoU,ms\nHybrid,0.92,99\n", encoding="utf-8")
    assert compare_csv(a, b) == 1
    b.write_text("method,IoU,ms\nHybrid,0.93,99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Divergent"):
        compare_csv(a, b)
    assert compare_csv(a, b, atol=0.02) == 1


def test_tolerant_json_comparison_checks_values_shapes_and_provenance():
    expected = {"command": [1, 0.125], "input_sha256": "abc"}
    check_json_values(expected, {**expected, "command": [1, 0.126]}, 0.01, "recipe.json")
    with pytest.raises(ValueError, match=r"recipe\.json\.command\[1\]"):
        check_json_values(expected, {**expected, "command": [1, 0.14]}, 0.01, "recipe.json")
    with pytest.raises(ValueError, match=r"recipe\.json\.command"):
        check_json_values(expected, {**expected, "command": [1]}, 0.01, "recipe.json")
    with pytest.raises(ValueError, match=r"recipe\.json\.input_sha256"):
        check_json_values(expected, {**expected, "input_sha256": "abd"}, 0.01, "recipe.json")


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


def test_openmp_fallback_detects_conda_base_of_windows_venv(tmp_path, monkeypatch):
    base = tmp_path / "conda-base"
    venv = tmp_path / "venv"
    conda_library = base / "Library" / "bin"
    torch_library = venv / "Lib" / "site-packages" / "torch" / "lib"
    conda_library.mkdir(parents=True)
    torch_library.mkdir(parents=True)
    (torch_library / "libiomp5md.dll").touch()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "win32")
        patch.setattr(sys, "prefix", str(venv))
        patch.setattr(sys, "base_prefix", str(base))
        patch.delenv("CONDA_PREFIX", raising=False)
        assert not has_dual_openmp()
        (conda_library / "libiomp5md.dll").touch()
        assert has_dual_openmp()
