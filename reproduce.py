"""Run TwinLitho_Hybrid.ipynb in the current Python environment and verify outputs."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
import nbformat
import numpy as np

from twinlitho_hackathon import configure_runtime

configure_runtime()
import torch

ROOT = Path(__file__).resolve().parent
CSV_FILES = (
    "benchmark.csv",
    "training.csv", "refinement_validation.csv", "window_validation.csv",
    "benchmark_per_layout.csv", "benchmark_summary.csv", "paired_vs_hybrid.csv",
    "robustness_per_layout.csv", "robustness_summary.csv", "robustness_paired.csv",
    "failure_decomposition.csv", "virtual_summary.csv", "virtual_audit_pairs.csv",
    "virtual_audit_summary.csv",
)
EXACT_FILES = ("window_policies.json", "drift_fiducials.json")
MAP_FILES = ("hybrid_maps.npz", "portfolio_maps.npz")
V2_FILES = {"inverse.json", "forward.json", "virtual_result.json"} | {
    f"{scan}_{mode}.{suffix}" for scan in ("raster", "serpentine")
    for mode in ("direct", "compensated") for suffix in ("json", "csv")
}


def _values_match(a, b, atol):
    if a == b:
        return True
    if atol <= 0:
        return False
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if np.isnan(fa) and np.isnan(fb):
        return True
    return bool(np.isclose(fa, fb, rtol=0.0, atol=atol))


def compare_csv(left, right, atol=0.0):
    def scientific_rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return [{key: value for key, value in row.items() if key != "ms"}
                    for row in csv.DictReader(stream)]

    expected = scientific_rows(left)
    actual = scientific_rows(right)
    if not expected or len(expected) != len(actual):
        raise ValueError(f"Divergent or empty table: {left.name}")
    for row_a, row_b in zip(expected, actual, strict=True):
        if row_a.keys() != row_b.keys() or any(
            not _values_match(row_a[k], row_b[k], atol) for k in row_a
        ):
            raise ValueError(f"Divergent table values: {left.name}")
    return len(expected)


def checked_metadata(path, atol):
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("preparation_seconds", "platform", "cpu", "threads", "dual_openmp_fallback"):
        data.pop(key, None)
    if atol > 0:
        for key in ("python", "torch", "numpy", "scipy"):
            data.pop(key, None)
    else:
        data["python"] = data["python"].split(".")[:2]
    for model in data["model_rows"]:
        model.pop("seconds", None)
    return data


def check_json_values(expected, actual, atol, location):
    if type(expected) is type(actual):
        if isinstance(expected, dict) and expected.keys() == actual.keys():
            for key in expected:
                check_json_values(expected[key], actual[key], atol, f"{location}.{key}")
            return
        if isinstance(expected, list) and len(expected) == len(actual):
            for index, (before, after) in enumerate(zip(expected, actual, strict=True)):
                check_json_values(before, after, atol, f"{location}[{index}]")
            return
        if expected == actual or (isinstance(expected, float) and _values_match(expected, actual, atol)):
            return
    raise ValueError(f"Divergent JSON values: {location}")


def compare(left, right, atol=0.0):
    if left.resolve() == right.resolve():
        raise ValueError("Comparison requires two different directories.")
    metadata = [checked_metadata(path / "run_metadata.json", atol) for path in (left, right)]
    check_json_values(*metadata, atol, "run_metadata.json")
    count = sum(compare_csv(left / name, right / name, atol=atol) for name in CSV_FILES)
    maps = 0
    for name in MAP_FILES:
        with np.load(left / name, allow_pickle=False) as a, np.load(right / name, allow_pickle=False) as b:
            if not a.files or a.files != b.files:
                raise ValueError(f"Divergent map keys: {name}")
            ok = all(
                a[k].shape == b[k].shape and a[k].dtype == b[k].dtype
                and (np.array_equal(a[k], b[k]) if atol == 0.0
                     else np.allclose(a[k], b[k], rtol=0.0, atol=atol))
                for k in a.files
            )
            if not ok:
                raise ValueError(f"Divergent maps: {name}")
            maps += len(a.files)
    a, b = (torch.load(path / "model_weights.pt", map_location="cpu", weights_only=True)
            for path in (left, right))
    if not a or a.keys() != b.keys() or any(
        a[method].keys() != b[method].keys() or any(
            a[method][param].shape != b[method][param].shape
            or a[method][param].dtype != b[method][param].dtype
            or not (torch.equal(a[method][param], b[method][param]) if atol == 0.0
                 else torch.allclose(a[method][param], b[method][param], rtol=0.0, atol=atol))
            for param in a[method]
        ) for method in a
    ):
        raise ValueError("Trained model weights diverge.")
    v2_left = sorted(p.relative_to(left) for p in (left / "v2").iterdir() if p.is_file())
    v2_right = sorted(p.relative_to(right) for p in (right / "v2").iterdir() if p.is_file())
    if {path.name for path in v2_left} != V2_FILES or v2_left != v2_right:
        raise ValueError("Both runs must produce the v2.0 inverse, forward, replay and recipe artifacts.")
    faults = [json.loads((path / "failure_case.json").read_text(encoding="utf-8"))
              for path in (left, right)]
    for fault in faults:
        fault.pop("ms", None)
    check_json_values(*faults, atol, "failure_case.json")
    for name in (*map(Path, EXACT_FILES), *v2_left):
        if atol == 0.0:
            a_text, b_text = ((path / name).read_bytes().replace(b"\r\n", b"\n")
                              for path in (left, right))
            if a_text != b_text:
                raise ValueError(f"Divergent file: {name}")
        elif name.suffix == ".csv":
            compare_csv(left / name, right / name, atol=atol)
        else:
            values = [json.loads((path / name).read_text(encoding="utf-8")) for path in (left, right)]
            check_json_values(*values, atol, str(name))
    mode = "exact scientific match" if atol == 0.0 else f"within atol={atol:g}"
    print(f"Matched {count:,} scientific CSV rows, {maps} map stacks, "
          f"{len(a)} model weight sets, and {len(v2_left)} v2 files ({mode}, excluding latency).")


def run(notebook_path, output):
    notebook = nbformat.read(notebook_path, as_version=4)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    kernel_name = "twinlitho-in-process-env"
    with TemporaryDirectory() as scratch:
        spec = Path(scratch) / kernel_name
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "TwinLitho (reproduction)", "language": "python",
        }), encoding="utf-8")
        specs = KernelSpecManager(kernel_dirs=[scratch], ensure_native_kernel=False)
        manager = KernelManager(kernel_name=kernel_name, kernel_spec_manager=specs)
        client = NotebookClient(notebook, km=manager, timeout=1800,
                                resources={"metadata": {"path": str(notebook_path.parent)}})
        client.execute(cleanup_kc=True, env={
            **os.environ,
            "IPYTHONDIR": str(Path(scratch) / "ipython"),
            "JUPYTER_CONFIG_DIR": str(Path(scratch) / "jupyter"),
            "MPLCONFIGDIR": str(Path(scratch) / "matplotlib"),
            "TWINLITHO_OUTPUT": str(output),
        })
    nbformat.validate(notebook)
    nbformat.write(notebook, output / "TwinLitho_executed.ipynb")
    print(f"Execution complete: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results_replay"))
    parser.add_argument("--compare", type=Path, help="Reference directory to check outputs against.")
    parser.add_argument("--compare-only", action="store_true", help="Compare existing directories only.")
    parser.add_argument("--atol", type=float, default=0.0,
                        help="Optional absolute tolerance for cross-OS/cross-PyTorch comparison.")
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    if args.compare_only and args.compare is None:
        parser.error("--compare-only requires --compare")
    if args.compare and args.compare.resolve() == args.output.resolve():
        parser.error("--output and --compare must point to different directories")
    if not args.compare_only:
        run(ROOT / "TwinLitho_Hybrid.ipynb", args.output)
    if args.compare is not None:
        compare(args.compare, args.output, atol=args.atol)


if __name__ == "__main__":
    main()
