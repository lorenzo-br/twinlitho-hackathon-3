"""Configure OpenMP/DLL runtime safely before pytest imports numerical modules."""

from twinlitho_hackathon import configure_runtime

configure_runtime(preferred_threads=2)
