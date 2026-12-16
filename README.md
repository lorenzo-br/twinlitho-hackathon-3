# TwinLitho 3.21 — Hybrid Physics–ML EBL Dose Optimization & Digital Twin

Reproducible physics–ML inverse lithography pipeline and TwinLitho v2.0 digital twin extension for **Microscopy Hackathon 3 · Challenge 3.21 (TwinLitho)**.

- [Two-page project summary](submission/TwinLitho_3.21_Summary.pdf)
- [Two-minute project video](submission/TwinLitho_3.21_Pitch.mp4) and [English captions](submission/TwinLitho_3.21_Pitch.en.srt)
- [Executed Jupyter Notebook (`TwinLitho_Hybrid.ipynb`)](TwinLitho_Hybrid.ipynb)
- [Self-Contained HTML Report (`TwinLitho_Report.html`)](TwinLitho_Report.html)
- [Structured Submission Report (`REPORT.md`, following `SUBMISSION.md`)](REPORT.md)
- [Technical Plan & Protocol (`PLAN.md`)](PLAN.md)
- [Validation & Reproducibility Ledger (`VALIDATION.md`)](VALIDATION.md)
- [Official 9-Column Per-Layout Benchmark (`results/benchmark.csv`)](results/benchmark.csv)
- [Programmatic Results Summary (`results/RESULTS.md`)](results/RESULTS.md)

## Quick Highlights (Official Splits)

| Method | Held-out IoU (n=12) | Unseen bowties IoU (n=8) | Process shift IoU (n=12) | Missing contours (shift) | Mean CPU time (1-thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.129 | 0.652 | 0.003 | 10/12 | <0.01 ms |
| Physics 35 | 0.320 | 0.795 | 0.082 | 6/12 | 32.9 ms |
| ML (official) | 0.207 | 0.794 | 0.097 | 8/12 | 0.6 ms |
| ML + refine 5 | 0.240 | 0.762 | 0.069 | 8/12 | 5.2 ms |
| Analytic prior (0 steps) | 0.744 | 0.877 | 0.190 | 4/12 | 1.1 ms |
| Nominal CNN (1,505 params) | 0.903 | 0.926 | 0.241 | 3/12 | 2.2 ms |
| **Robust CNN (1,505 params)** | 0.817 | 0.961 | **0.274** | **0/12** | **2.2 ms** |
| **Window search (0 grad steps)** | 0.901 | 0.955 | 0.272 | 2/12 | **9.6 ms** |
| **Hybrid + window** | **0.924** | **0.987** | **0.276** | 3/12 | 47.1 ms |

Timings are from one CPU thread on an Intel Core i9-13900KF under Windows. Each layout uses the median of three warmed predictions. Training and forward scoring are outside the timer.

## Environment Setup (Windows, Linux, macOS)

The verified Windows x64 CPU setup uses Python 3.11.7 and `python -m pip install -r requirements-cpu.txt`. The options below support additional environments.

### Option A — Conda (recommended)

```bash
conda env create -f environment.yml
conda activate TwinLitho
```

### Option B — Virtualenv / pip

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Pin the Official Upstream TwinLitho Checkout

If `TwinLitho/` is not already placed alongside `TwinLitho_Hackathon/`, clone the pinned commit and point `TWINLITHO_REPO` to it. The code verifies both the upstream notebook SHA-256 and the embedded `twinlitho_workflows.py` source automatically.

```bash
git clone https://github.com/KenanElibol/TwinLitho.git TwinLitho
git -C TwinLitho checkout 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f
# Linux/macOS: export TWINLITHO_REPO="$(pwd)/TwinLitho"
# Windows PowerShell: $env:TWINLITHO_REPO = (Resolve-Path TwinLitho).Path
```

## Reproduce and Verify

All training runs from scratch on CPU (`seed=321`, 18 epochs) and writes outputs to `results/` (or `$TWINLITHO_OUTPUT` if set).

```bash
# 1. Run the unit and regression test suite
python -m pytest -q

# 2. Replay the full notebook in a fresh headless kernel and verify scientific parity
python reproduce.py --output results_replay --compare results
# Across different OS/PyTorch builds, pass a small floating-point tolerance:
# python reproduce.py --output results_replay --compare results --atol 1e-5

# 3. Run the second-seed sensitivity audit with the primary policies frozen
python seed_sensitivity.py --results results --checkpoint results/seed_821_weights.pt
# 4. Repeat the experimental selector test on the 48-layout holdout
python selector_trial.py --second-checkpoint results/seed_821_weights.pt
```

## Artifact Map

| Artifact | Contents |
| --- | --- |
| [results/benchmark.csv](results/benchmark.csv) | Official submission CSV: exact 9 reference columns (`split,family,seed,method,ms,mean_dose,IoU,Dice,edge_nm`) across the 3 official splits only (384 rows) |
| [results/benchmark_per_layout.csv](results/benchmark_per_layout.csv) & [benchmark_summary.csv](results/benchmark_summary.csv) | Extended per-layout diagnostics (16 columns) and aggregated summaries across all 6 splits (official + fresh confirmation) |
| [results/RESULTS.md](results/RESULTS.md) & [run_metadata.json](results/run_metadata.json) | Programmatic summary, software versions, seeds, source SHA-256 hashes, calibration records, and exact split definitions |
| [results/training.csv](results/training.csv), [refinement_validation.csv](results/refinement_validation.csv), [window_validation.csv](results/window_validation.csv) | Pre-test training and hyperparameter selection logs |
| [results/robustness_per_layout.csv](results/robustness_per_layout.csv), [robustness_summary.csv](results/robustness_summary.csv) & [robustness_paired.csv](results/robustness_paired.csv) | Eight methods on 32 fresh layouts, with 24 joint perturbations, Moffat-core PSF transfer and paired layout-level comparisons |
| [results/failure_case.json](results/failure_case.json) & [failure_decomposition.csv](results/failure_decomposition.csv) | Worst-case failure diagnosis (`rings 103`) isolating gain, core, drift, and combined effects |
| [results/seed_sensitivity.csv](results/seed_sensitivity.csv) & [seed_audit.csv](results/seed_audit.csv) | Independent second-seed (`821`) benchmark and robustness verification |
| [results/model_weights.pt](results/model_weights.pt) | State dicts of the three trained 1,505-parameter CNNs (`torch.load(..., weights_only=True)`) |
| [results/virtual_summary.csv](results/virtual_summary.csv) & [results/v2/](results/v2) | Reimportable inverse prediction, forward result, time-resolved replay and raster/serpentine recipes (JSON/CSV) |
| [results/virtual_audit_pairs.csv](results/virtual_audit_pairs.csv) & [virtual_audit_summary.csv](results/virtual_audit_summary.csv) | Paired direct and compensated serpentine exposures for 12 held-out layouts and three drift profiles |
| [results/selector_trial.json](results/selector_trial.json) & [selector_trial_per_layout.csv](results/selector_trial_per_layout.csv) | Frozen alternative selector evaluated on 48 fresh layouts and 24 new joint perturbations with two model seeds. The released method is `Hybrid + window`. |

All fabrication outcomes are simulated. The participant work began after the December 15, 2026 hackathon opening. The reference benchmark, v2.0 workflow engine and bundled PMMA/Si and HSQ/Si records are credited to Kenan Elibol and the original sources listed in the upstream materials. [Official TwinLitho repository](https://github.com/KenanElibol/TwinLitho/tree/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f) · [Upstream MIT notice](UPSTREAM_LICENSE.txt)
