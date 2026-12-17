# FineWare — Technical Plan and Validation Protocol

This solution predicts bounded spatial electron-dose maps on an $80 \times 80$ lattice at $0.5\text{ nm/px}$ ($40 \times 40\text{ nm}$ field), constrained to $[0, 4]$ in reference-threshold units, and converts planned dose maps into quantized TwinLitho v2.0 virtual instrument recipes with fiducial-based time-resolved drift compensation.

## 1. Upstream Reference and Experimental Design

- **Pinned official baseline**: `TwinLitho` commit `4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f`. All four official input SHA-256 digests and the embedded `twinlitho_workflows.py` source are verified automatically at runtime. [Input manifest](../challenge/README.md) All 128 official benchmark rows (`Uniform`, `Physics 35`, `ML`, `ML + refine 5`) are checked for numerical parity (`< 2e-10`).
- **Disjoint geometry splits**:
  - Training: 288 layouts (`lines`, `dots`, `rings`, seeds `0–95`).
  - Checkpoint & refinement validation: 36 layouts (`lines`, `dots`, `rings`, seeds `1000–1011`) under held-out local validation processes.
  - Window-policy validation: 24 layouts (`lines`, `dots`, `rings`, seeds `1200–1207`) under separate selection processes.
  - Official benchmark: 12 held-out layouts (`100–103`), 8 unseen `bowtie` nanocavities (`200–207`), and the 12 held-out layouts evaluated under the public shifted process (`dx=4, dy=0, gain=0.87, core=1.35`).
  - Fresh confirmation splits: 24 layouts (`700–707`), 8 fresh `bowtie` layouts (`900–907`), and an independent compound process shift.
  - Independent robustness audit: 32 fresh layouts (`1300–1307`, `1400–1407`), 1D sweeps, 24 joint 6D Latin Hypercube perturbations, and Moffat-core PSF sensitivity.
- **Primary split isolation**: `bowtie` never appears in training or validation, and the exact public shifted process is not used in training, validation, planning, or audit windows. The planning window is symmetric in drift, but one of its eight drifted stress scenarios (`dx=4, dy=0, gain=0.88, core=1.342, fraction=0.20`) is close to the public shift (`dx=4, dy=0, gain=0.87, core=1.35, fraction=0.18`).
- **Submission-compliant CSV export**: `results/benchmark.csv` contains strictly the 3 official splits and the exact 9 columns matching `reference-results/benchmark.csv`, while `results/benchmark_per_layout.csv` retains extended diagnostics across all 6 splits.

## 2. Differentiable Forward Model

For process $p$, exposure is $E_p(D) = g\,S_{\Delta x, \Delta y}(K * D)$ with unit-integral two-Gaussian PSF $K$, zero boundary padding, integer translation without wrap-around, and hard development $E \ge 1$. `FFTExposure` computes exact linear convolutions via zero-padded real 2D FFTs (`fft_size = next_fast_len(2N - 1)`) and pre-allocated shifted slices. Numerical verification checks center/border impulses, dense/random maps, broad halos, extreme drift, inner-product adjoint parity (`< 1e-12`), and finite-difference directional gradients (`< 1e-7`).

## 3. Physics-in-the-Loop Predictor, Refinement, and Window Portfolio

- **Analytic prior (0 steps, 0 parameters)**: drift-aligned target mask boosted inversely by local PSF context and encoded in logit space (`cap * sigmoid(prior_logit)`), included as an explicit ablation row.
- **Residual `DoseCNN` (1,505 parameters)**: operates at native $80 \times 80$ resolution on 5 channels (aligned target, clipped signed contour distance, PSF context, squared context, logit prior) with 3 depthwise-separable dilated residual blocks (`dilation = 1, 2, 4`, width `16`) and zero-initialized final layer so training begins from the analytic prior. Output $4\,\sigma(\cdot)$ guarantees $D \in [0, 4]$.
- **Training regimes**:
  1. `Supervised CNN`: weighted MSE against 35-step `Physics 35` labels.
  2. `Nominal CNN`: soft Dice + contour-weighted margin logistic loss + linear dose penalty through `FFTExposure` at the nominal process.
  3. `Robust CNN`: same fabrication loss evaluated jointly at the nominal process plus two randomly sampled local perturbations per mini-batch, weighting both mean and worst-case scenario loss.
- **Bounded refinement (`Hybrid` and `Analytic refine`)**: fixed-step projected Adam (`lr=0.20`) over `train_processes`, with `(steps, risk)` frozen on `VALID_CASES`. The constant schedule scored higher than damping and tapering on the two validation splits of lines, dots and rings.
- **Process-window portfolio (`Window search` and `Hybrid + window`)**: evaluates 15 (`Window search`) or 25 (`Hybrid + window`) capped dose-scaled proposals across the nominal process plus 12 symmetric perturbations using batched FFTs. `Hybrid + window` shares the extracted CNN features and `Robust CNN` tensor directly with the refiner to avoid redundant recomputation. Selection enforces a nominal IoU drop guard ($\varepsilon$) and maximizes a weighted sum of nominal IoU, mean shifted IoU, and worst-quartile shifted IoU (tie-broken by lower mean dose).

## 4. TwinLitho v2.0 Digital Twin and Drift Compensation

- Exports the inverse prediction and reimports the target, process settings and dose through `twinlitho_workflows.load_result`. The reimport drives forward scoring and virtual recipe generation with dwell quantization, dwell bounds, blanking during moves, and raster/serpentine ordering.
- Models time-resolved beam drift at shot midpoints via sparse bilinear deposition tracking boundary charge loss.
- Estimates linear drift from 7 noisy pre-write fiducial measurements while evaluating under an out-of-sample drift trajectory containing an unmodeled nonlinear sinusoidal excursion during writing.
- Pre-compensates the discrete dose grid via Nesterov-accelerated projected least squares with sub-half-tick numerical dust zeroed prior to quantization so `skipped` accurately reports only genuinely min-dwell-limited shots.
- Reports delivered dose RMSE, developed IoU, plan-transfer IoU, duration, skipped/clipped counts, and total blanked beam deflection travel (`total_move_nm`), kept strictly separate from the original ML benchmark table.
- Preserves the published PMMA/Si and HSQ/Si calibration exercises from the upstream notebook.
- Replays matched direct and compensated serpentine trials for 12 held-out layouts and three prespecified trajectory profiles.

## 5. Exact Planner and Closed-Loop Experiments

- **Primary method (`Exact window, fast hybrid`)**: a label-free CNN proposes the dose, 40 solver steps refine it through the simulator, and the worst-pixel margin certifies the nominal pattern. Failed certificates trigger more steps and then the full planner.
- **Declared alternatives**: `Exact window` (no CNN), `balanced` (nominal weight 0.35), and `robust` (nominal weight 0.15).
- **Planning range**: the joint ranges of `audit.py`, with drift of up to 2 px. They contain the public shift, so shifted and joint-audit scores are in-range results. A separate check covers processes outside the range.
- **Additional layouts**: CNN training uses seeds `0–95` and `10000–10599` of lines, dots, and rings. Settings use validation seeds `1000–1011` and `1200–1207`. Coverage uses seeds `3000–3059`, the outside-range check uses `1700–1707`, and the closed-loop runs use `1600–1603` and `1800–1803`.
- **Virtual instrument**: the same program plans the commanded dose through drift, quantized dwell, and the v2.0 effective core.
- **Closed loop**: test exposures, process inference, and re-planning are reported separately from the official benchmark.

[Methods and results](REPORT.md#8-exact-dose-design-primary-method)

## 6. Verification Gates

1. Automated unit & regression suite (`python -m pytest -q`) covering forward/adjoint parity, split/process disjointness, official 9-column CSV schema, shared-refiner bit-for-bit parity, sub-half-tick cleanup, and v2.0 recipe round-trips.
2. Fresh headless execution and bitwise deterministic replay (`python reproduce.py --output results_replay --compare results`).
3. Second-seed sensitivity run (`python -m experiments.seed_sensitivity`, seed `821`) freezing all validation hyperparameters from seed `321`.
4. Tests of the exact planner against the official simulator (`tests/test_exact.py`): window scores, certificates, dose bounds, and kernel and drift parity.
5. Visual inspection of all 14 figures (including `origin='lower'` consistency, scale bars, and worst-case shifted-peak annotation) and reconciliation of every reported number against CSV/JSON outputs.
