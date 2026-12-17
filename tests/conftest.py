"""Configure OpenMP/DLL runtime safely before pytest imports numerical modules."""

import os

from twinlitho_hackathon import configure_runtime

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
configure_runtime(preferred_threads=1)
