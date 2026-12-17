"""Locate and verify the official challenge inputs without ML dependencies."""

import argparse
import hashlib
import os
from pathlib import Path

COMMIT = "4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f"
NOTEBOOK = "TwinLitho_Challenge.ipynb"
WORKFLOWS = "twinlitho_workflows.py"
RESISTS = "twinlitho_resists/parameters.csv"
BENCHMARK = "reference-results/benchmark.csv"
SHA256 = {
    NOTEBOOK: "9c359c72b5446dc8cee7c1c46923bc45e9f4320c8c6aec9b5ee2df423d9e3945",
    WORKFLOWS: "84731bb3275bc873b1ad1a1b632021f6e8075dee965b093c9bd0061bf75b3a3c",
    RESISTS: "ea9b1c6035f1a31a1845cde7bc13d5fe5fe4c07509c45b9bf5a780df6ba0ea91",
    BENCHMARK: "8c8dbba3e900cddc7746f4273b1407b04f4f60a56b8eaf0de058983a697cf23d",
}


def locate_checkout(checkout=None):
    hint = checkout or os.environ.get("TWINLITHO_REPO")
    if hint:
        return Path(hint).resolve()
    project = Path(__file__).resolve().parents[1]
    for candidate in (
        project / "challenge" / "TwinLitho",
        project.parent / "TwinLitho",
        project / "TwinLitho",
        Path.cwd(),
        Path.cwd().parent / "TwinLitho",
    ):
        if (candidate / NOTEBOOK).is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Official TwinLitho checkout not found. See challenge/README.md or set TWINLITHO_REPO to commit {COMMIT}."
    )


def verified_inputs(root):
    """Read and verify all consumed files before any upstream code runs."""
    inputs = {}
    for name, expected in SHA256.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing official input {path}. Use TwinLitho commit {COMMIT}.")
        content = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Official input SHA-256 mismatch for {path}. Use TwinLitho commit {COMMIT}.")
        inputs[name] = content.decode("utf-8")
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, nargs="?", help="Path to the official TwinLitho checkout.")
    args = parser.parse_args()
    try:
        root = locate_checkout(args.checkout)
        verified_inputs(root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Verified {len(SHA256)} official inputs from {root} at TwinLitho commit {COMMIT}.")
    for name, digest in SHA256.items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
