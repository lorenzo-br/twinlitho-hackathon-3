# TwinLitho 3.21 — Validation & Reproducibility Ledger

## 1. Pinned Reference, Environment, and Deterministic Replay

- **Official checkout**: `TwinLitho` commit `4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f` (notebook SHA-256 and embedded `twinlitho_workflows.py` verified automatically on every run).
- **Verified runtime**: `Python 3.11.7`, `PyTorch 2.4.0+cpu`, `NumPy 1.26.4`, `SciPy 1.11.4`, `Matplotlib 3.8.0` on Windows 10 x64 (`dual_openmp_fallback: true`, automatically capping to 1 thread in Intel MKL + PyTorch dual-`libiomp5md.dll` environments to prevent both OpenMP aborts and multi-thread buffer corruption).
- **Independent headless replay (`python reproduce.py --output results_replay --compare results`)**:
  - Confirmed **exact bitwise match** across **13,216 scientific CSV rows** (14 CSV files including `results/benchmark.csv`), **264 map stacks** (`hybrid_maps.npz` + `portfolio_maps.npz`), **3 trained CNN weight sets** (`model_weights.pt`), `failure_case.json`, `window_policies.json`, `drift_fiducials.json`, and all **11 `results/v2/` outputs** (excluding timings).

## 2. Verification Coverage

| Verification Gate | Result |
| --- | --- |
| Automated unit & regression tests (`TwinLitho_Hackathon` + official `TwinLitho`) | **17 + 6 passed**, including a Windows-venv regression check for inherited Conda OpenMP |
| Official `benchmark.csv` schema compliance (`SUBMISSION.md` item 3) | **Exact 9 columns**, 3 official splits only (`384` rows = `32 × 12` methods) |
| Upstream 128-row baseline parity (`Uniform`, `Physics 35`, `ML`, `ML + refine 5`) | Max error `0.0` (IoU, Dice, contour), `3.00e-15` (mean dose) |
| Differentiable `FFTExposure` forward parity | `3.55e-15` (`float64`), `1.53e-6` (`float32`) |
| Adjoint inner-product & directional finite-difference gradient | `1.94e-16` (adjoint), `2.05e-10` (directional gradient) |
| Extended benchmark & robustness audit rows | `1,056` per-layout benchmark rows (6 splits), `11,520` robustness audit evaluations |
| Shared-refiner parity (`DosePortfolio` vs. standalone `Hybrid`) | Exact bitwise equality confirmed by `test_shared_attributes_and_refiner_match_independent_predictions` |
| Figures & HTML export | 14 English figures (`origin="lower"`, `10 nm` scale bars, unified styling), exported in [TwinLitho_Report.html](TwinLitho_Report.html) |
| Digital twin v2.0 interoperability (`desktop.py` + `twinlitho_workflows.py`) | Inverse JSON reimport verified. Continuous forward IoU `0.9624` and temporal compensated serpentine IoU `0.9559`. JSON/CSV commands, dwell bounds, blanking and charge accounting are checked. |

## 3. Official Split Summary (Primary Seed `321` vs. Second Seed `821`)

On seed `821`, all three CNNs are retrained from scratch while keeping the refinement budget (`14` steps, `risk=0.20`) and both window policies frozen from seed `321`.

| Official Split | Analytic prior | Nominal CNN | Robust CNN | Hybrid (`321`) | Window search (`321` / `821`) | Hybrid + window (`321` / `821`) | Physics 35 |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Held-out layouts | 0.7441 | 0.9033 | 0.8170 | 0.8884 | `0.9011` / `0.9094` | **`0.9245`** / **`0.9341`** | 0.3198 |
| Unseen bowties | 0.8769 | 0.9258 | 0.9608 | 0.9866 | `0.9547` / `0.9555` | **`0.9866`** / **`0.9870`** | 0.7950 |
| Process shift | 0.1904 | 0.2412 | 0.2740 | 0.2567 | `0.2715` / `0.2787` | **`0.2761`** / `0.2677` | 0.0823 |

- **Independent robustness audit (`32` layouts × `24` joint LHS perturbations + Moffat PSF)**:
  - Seed `321`: `Robust CNN` achieves joint mean `0.542`, lower-tail `p10 = 0.227`, and Moffat PSF `0.741`; `Hybrid + window` achieves nominal `0.949`, joint mean `0.520`, `p10 = 0.123`, and Moffat PSF `0.643`.
  - Seed `821`: `Robust CNN` maintains joint mean `0.542`, `p10 = 0.219`, and Moffat PSF `0.727`; `Hybrid + window` maintains nominal `0.945`, joint mean `0.522`, `p10 = 0.135`, and Moffat PSF `0.652`.
- **Refinement schedule ablation note**: An intermediate ablation testing first-step damping (`0.45 * lr`) and final-quarter cosine taper scored strictly lower on validation (`0.7133` vs. `0.7152` on `VALID_CASES`; `0.7207` vs. `0.7220` on `WINDOW_VALIDATION_CASES`) on lines, dots and rings. The validation-winning constant `lr=0.20` schedule was therefore retained.

## 4. Observed Failures and Simulation Limits

- **Worst failure (`rings 103`, Process shift)**: IoU drops from `0.879` (nominal) to `0.000` (`731/731` missed pixels, `0` unintended, `in-target peak = 0.909`, `global peak = 0.913 < 1.0`). Under an unobserved `+1.0 nm` x-drift combined with `0.87` gain and `1.35 nm` core broadening, the tested hybrid dose fails to reach the development threshold. The robust CNN dose reaches IoU `0.227` under the same combined shift.
- **Digital twin v2.0 (`bowtie 205`)**: Fiducial-based compensation improves delivered dose RMSE from `0.4232` to `0.1067` and developed IoU from `0.821` to `0.956` (`44` min-dwell skipped points, `0` clipped). Serpentine reduces blanked beam deflection travel by `49.0%` (`1,220 nm` vs. `2,394 nm`), though official `v2.recipe` timing (`estimated_us`) uses fixed per-point settling and excludes physical deflector slew/flyback time.
- **Experimental calibration**: The published HSQ two-line fit hits the upper `sigma = 20.00 nm` bound and predicts `0.00 nm` for a `6.30 nm` measured dot, illustrating the limited transferability of reduced-order local models to experimental fabrication. All reported fabrication scores come from simulation.

See [results/seed_sensitivity.csv](results/seed_sensitivity.csv) and [results/seed_audit.csv](results/seed_audit.csv) for complete second-seed tables.

A fresh Windows virtual environment built from the pinned CPU requirements also passed the 17 participant tests. The runtime detects the base Conda OpenMP library when the venv inherits that installation and selects one thread before running PyTorch.

The paired digital-twin holdout covers 36 executions per method across 12 layouts and three trajectories. Compensation improves IoU in 36 pairs, with median gain +0.182 and minimum gain +0.107. [Per-trial records](results/virtual_audit_pairs.csv)

## 5. Frozen Selector Trial

The candidate prioritized keeping the developed pattern nonempty over the fixed planning window. On 48 fresh layouts and 24 fresh joint process conditions, its p10 IoU improvements were `+0.0045` and `+0.0106` for seeds 321 and 821. Its worst mean nominal losses by family were `−0.0424` and `−0.0342`, respectively. Both seeds missed the `+0.030` p10 improvement and `−0.010` nominal loss gates. The released benchmark uses the original `Hybrid + window`. [Gate outcomes](results/selector_trial.json)
