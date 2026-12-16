"""Hybrid physics-ML solution for TwinLitho 3.21."""

import os
from pathlib import Path
import sys


def has_dual_openmp():
    """Detect Conda OpenMP alongside PyTorch, including in a derived venv."""
    if sys.platform != "win32":
        return False
    conda_prefix = os.environ.get("CONDA_PREFIX")
    prefixes = {sys.prefix, sys.base_prefix}
    if conda_prefix:
        prefixes.add(conda_prefix)
    if not any((Path(prefix) / "Library" / "bin" / "libiomp5md.dll").is_file()
               for prefix in prefixes):
        return False
    for base in (Path(sys.prefix) / "Lib" / "site-packages", *map(Path, sys.path)):
        if (base / "torch" / "lib" / "libiomp5md.dll").is_file():
            return True
    return False


def configure_runtime(preferred_threads=4):
    """Configure thread counts and Windows DLL/OpenMP safety before computation."""
    dual = has_dual_openmp()
    if sys.platform == "win32":
        dlls = Path(sys.prefix) / "Library" / "bin"
        if dlls.is_dir():
            os.add_dll_directory(str(dlls))
    if dual:
        # Coexisting MKL and PyTorch libiomp5md.dll corrupt multi-threaded OpenMP
        # reductions; force 1 thread to prevent both aborts and silent corruption.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        threads = 1
    else:
        threads = min(preferred_threads, os.cpu_count() or 1)
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    return threads, dual


if has_dual_openmp():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
