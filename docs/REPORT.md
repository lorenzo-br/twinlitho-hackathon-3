# FineWare — Participant Submission Report

This report follows the outline specified in `TwinLitho/docs/SUBMISSION.md`. The primary results come from the seed 321 replay and are documented in `results/benchmark.csv`, `results/benchmark_summary.csv`, `results/robustness_summary.csv`, `results/failure_decomposition.csv`, `results/virtual_summary.csv`, and `results/run_metadata.json`.

---

## 1. Method

### Differentiable Forward Operator (`FFTExposure`)
We reimplement the official reduced-order exposure operator $E_p(D) = g\,S_{\Delta x,\Delta y}(K * D)$ in PyTorch using zero-padded 2D real FFTs (`fft_size = next_fast_len(2N - 1) = 160`) with pre-allocated shifted slicing and exact zero boundary conditions. Verification against `TwinLitho.forward` and `TwinLitho.adjoint` yields maximum errors of `3.55e-15` (`float64`), `1.53e-6` (`float32`), `1.94e-16` (adjoint inner product), and `2.05e-10` (central finite-difference directional derivative).

### Model Inputs, Architecture, and Dose Constraints
Given a binary $80 \times 80$ target mask $Y$ ($0.5\text{ nm/px}$), we construct five physics-informed input channels on the native dose grid:
1. Nominal drift-aligned mask $\tilde{Y} = S_{-\Delta x, -\Delta y}(Y)$;
2. Clipped signed Euclidean contour distance $\operatorname{clip}(d_{\text{signed}} / 8, -1, 1)$;
3. Nominal PSF context $c = K * \tilde{Y}$;
4. Squared context $c^2$;
5. Logit-encoded analytic dose prior (`Analytic prior`), which boosts dose inversely with local context ($\tilde{Y} \cdot \operatorname{clip}(1.18 / \max(c, 0.25), 1.15, 3.92)$) plus a small boundary skirt.

`DoseCNN` (1,505 parameters) passes these 5 channels through a $1 \times 1$ stem, three depthwise-separable dilated residual blocks (`dilation = 1, 2, 4`, width `16`, `GroupNorm(4, 16)`, `SiLU`), and a zero-initialized $1 \times 1$ head predicting a residual logit correction $\Delta z$. The final dose is $D = 4\,\sigma(z_{\text{prior}} + \Delta z)$, guaranteeing finite values strictly in $[0, 4]$ without post-hoc clipping.

### Loss Function and Training Regimes
For each scenario exposure $E_s$, our physics-in-the-loop fabrication loss combines soft Dice (steepness $14$) with a contour-emphasized margin logistic loss (distance-dependent margin $m \in [0.0225, 0.18]$) and a linear dose penalty ($0.009\,\bar{D}$):
$$\mathcal{L}_s = 0.55\,\mathcal{L}_{\text{Dice}}(E_s, Y) + 0.45\,\mathcal{L}_{\text{margin}}(E_s, Y), \qquad \mathcal{L} = (1 - \lambda)\,\mathcal{L}_0 + \lambda\left(0.75\,\overline{\mathcal{L}_{s>0}} + 0.25\,\max_{s>0}\mathcal{L}_s\right) + 0.009\,\bar{D}.$$

We train three identical networks on CPU for 18 epochs (`AdamW`, cosine schedule `4e-3 -> 5e-4`, batch size `12`):
- **Supervised CNN**: weighted MSE against 35-step `Physics 35` labels.
- **Nominal CNN**: $\mathcal{L}$ at the nominal process only ($\lambda = 0$).
- **Robust CNN**: $\mathcal{L}$ jointly at the nominal process plus two randomly sampled local perturbations per batch ($\lambda = 0.52$).

### Physics Refinement and Process-Window Portfolio Selection
- **Hybrid**: initializes from `Robust CNN` and runs 14 projected Adam steps (`lr = 0.20`, `risk = 0.20`, frozen on `VALID_CASES`; ablation confirmed full `lr = 0.20` outperformed damped/tapered schedules on validation on the validation layouts of lines, dots and rings). **Analytic refine** runs the identical budget from `Analytic prior`.
- **Window search**: evaluates 15 capped dose-scaled proposals (`{Nominal CNN, Robust CNN, midpoint} × {1.00, 0.94, 1.06, 1.12, 1.18}`) across the nominal process plus 12 symmetric local perturbations via batched FFTs with **zero gradient iterations**.
- **Hybrid + window**: reuses the shared CNN features and `Robust CNN` tensor directly inside the refiner (eliminating redundant feature extraction and CNN inference), adding `Hybrid` and `0.5 * (Hybrid + Robust CNN)` for 25 total candidates. Candidate selection enforces a nominal IoU guard ($I_{\text{nom}} \ge \max I_{\text{nom}} - \varepsilon$) and maximizes weighted nominal, mean shifted, and worst-quartile shifted IoU, breaking ties by lower mean dose.

---

## 2. Reproduction

- **Commands**:
  ```bash
  python -m pytest -q
  python reproduce.py --output results_replay --compare results
  python -m experiments.seed_sensitivity --results results_replay
  ```
- **Environment and hardware.** Python 3.11.18, PyTorch 2.4.0+cpu, NumPy 1.26.4, SciPy 1.11.4, and Matplotlib 3.8.0 on Windows x64, with one CPU thread on an AMD Ryzen 7 5700X. See the [validation record](VALIDATION.md) for the exact comparison and the earlier Intel run.
- **Seeds**: primary experiment `SEED = 321` (18 epochs); independent sensitivity check `seed = 821`; audit LHS `AUDIT_SEED = 20261216`; upstream baseline reproduction `2026`.
- **Inference Timing Protocol**: wall-clock `perf_counter()` after warmup, taking the median over 3 repeats per layout and averaging across each split. Feature computation, CNN forward pass, refinement, and window scoring are all inside the timer; training and ground-truth forward scoring are strictly outside.
- **Bitwise Verification**: `python reproduce.py --output results_replay --compare results` independently re-executed `TwinLitho_Hybrid.ipynb` in a fresh headless kernel and verified exact bitwise equality across 13,216 scientific rows across 14 CSV files, 264 map stacks, three model weight sets, the primary diagnostics, and the 11 v2 artifacts (excluding timings).

---

## 3. Results

All 128 upstream reference rows (`Uniform`, `Physics 35`, `ML`, `ML + refine 5`) reproduce `reference-results/benchmark.csv` with maximum error `0.0` (IoU, Dice, contour) and `1.94e-15` (mean dose). The exact 9-column official per-layout submission table is saved at [results/benchmark.csv](../results/benchmark.csv).

### Official Split 1: Held-out layouts (`n = 12`, nominal process)

| Method | IoU | Dice | Contour (nm) | Undefined contours | Mean dose | Time (ms, 1-thread) | Δ IoU vs. Physics 35 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.129 | 0.189 | 2.449 | 6 | 0.292 | 0.00 | -0.191 |
| Physics 35 | 0.320 | 0.416 | 0.792 | 4 | 0.331 | 69.57 | +0.000 |
| ML | 0.207 | 0.252 | 0.904 | 8 | 0.311 | 1.77 | -0.113 |
| ML + refine 5 | 0.240 | 0.329 | 1.155 | 4 | 0.320 | 14.28 | -0.080 |
| Analytic prior (0 steps) | 0.744 | 0.817 | 0.258 | 1 | 0.450 | 2.11 | +0.424 |
| Supervised CNN | 0.385 | 0.468 | 0.972 | 3 | 0.369 | 4.07 | +0.065 |
| Nominal CNN | 0.903 | 0.947 | 0.099 | 0 | 0.511 | 3.97 | +0.583 |
| Robust CNN | 0.817 | 0.893 | 0.192 | 0 | 0.513 | 4.03 | +0.497 |
| Analytic refine | 0.898 | 0.944 | 0.099 | 0 | 0.522 | 55.53 | +0.578 |
| Hybrid | 0.888 | 0.938 | 0.104 | 0 | 0.518 | 57.92 | +0.569 |
| Window search | 0.901 | 0.946 | 0.109 | 0 | 0.527 | 18.57 | +0.581 |
| **Hybrid + window** | **0.924** | **0.959** | **0.086** | **0** | 0.530 | 77.56 | **+0.605** |

### Official Split 2: Unseen bowties (`n = 8`, nominal process)

| Method | IoU | Dice | Contour (nm) | Undefined contours | Mean dose | Time (ms, 1-thread) | Gap exposed / Bridged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Uniform | 0.652 | 0.789 | 0.968 | 0 | 0.219 | 0.00 | 0.0% / 0 |
| Physics 35 | 0.795 | 0.886 | 0.544 | 0 | 0.239 | 68.01 | 0.0% / 0 |
| ML | 0.794 | 0.885 | 0.570 | 0 | 0.296 | 1.74 | 0.0% / 0 |
| ML + refine 5 | 0.762 | 0.865 | 0.621 | 0 | 0.236 | 14.51 | 0.0% / 0 |
| Analytic prior (0 steps) | 0.877 | 0.934 | 0.330 | 0 | 0.252 | 2.30 | 0.0% / 0 |
| Supervised CNN | 0.801 | 0.890 | 0.534 | 0 | 0.254 | 4.37 | 0.0% / 0 |
| Nominal CNN | 0.926 | 0.961 | 0.197 | 0 | 0.298 | 4.31 | 4.6% / 0 |
| Robust CNN | 0.961 | 0.980 | 0.101 | 0 | 0.297 | 4.05 | 5.9% / 0 |
| Analytic refine | 0.985 | 0.993 | 0.038 | 0 | 0.355 | 55.09 | 5.4% / 0 |
| Hybrid | **0.987** | **0.993** | **0.029** | **0** | 0.362 | 57.93 | **2.1% / 0** |
| Window search | 0.955 | 0.977 | 0.120 | 0 | 0.314 | 16.48 | 7.5% / 0 |
| **Hybrid + window** | **0.987** | **0.993** | **0.029** | **0** | 0.362 | 76.70 | **2.1% / 0** |

### Official Split 3: Process shift (`n = 12`, nominal planner scored under `dx=4, dy=0, gain=0.87, core=1.35`)

| Method | IoU | Dice | Contour (nm) | Undefined contours | Mean dose | Time (ms, 1-thread) | Δ IoU vs. Physics 35 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.003 | 0.005 | 4.673 | 10 | 0.292 | 0.00 | -0.080 |
| Physics 35 | 0.082 | 0.127 | 1.941 | 6 | 0.331 | 69.57 | +0.000 |
| ML | 0.097 | 0.148 | 1.492 | 8 | 0.311 | 1.77 | +0.015 |
| ML + refine 5 | 0.069 | 0.105 | 2.233 | 8 | 0.320 | 14.28 | -0.014 |
| Analytic prior (0 steps) | 0.190 | 0.286 | 1.697 | 4 | 0.450 | 2.11 | +0.108 |
| Supervised CNN | 0.140 | 0.213 | 2.075 | 5 | 0.369 | 4.07 | +0.058 |
| Nominal CNN | 0.241 | 0.350 | 1.333 | 3 | 0.511 | 3.97 | +0.159 |
| **Robust CNN** | 0.274 | **0.399** | 1.399 | **0** | 0.513 | 4.03 | +0.192 |
| Analytic refine | 0.237 | 0.338 | 1.099 | 4 | 0.522 | 55.53 | +0.155 |
| Hybrid | 0.257 | 0.365 | 1.826 | 3 | 0.518 | 57.92 | +0.174 |
| Window search | 0.272 | 0.385 | 1.008 | 2 | 0.527 | 18.57 | +0.189 |
| **Hybrid + window** | **0.276** | 0.387 | **0.942** | 3 | 0.530 | 77.56 | **+0.194** |

### Independent Robustness Audit (32 fresh layouts × 24 joint LHS perturbations + Moffat PSF) & Second Seed (`821`)
- **Pareto complementarity**: On the 32-layout independent audit (`results/robustness_summary.csv`), `Hybrid + window` leads nominal accuracy (`0.949`), whereas **`Robust CNN`** achieves the highest joint-stress mean (`0.542` vs. `0.520`), best lower-tail `p10` (`0.227` vs. `0.123`), and strongest transfer to a long-tail Moffat-core PSF (`0.741` vs. `0.643`), as well as leading the fresh 24-layout `Extra process shift` split (`0.380` vs. `0.366`).
- **Second-seed stability (`seed = 821`, frozen policies from seed `321`)**: `Hybrid + window` obtains `0.934` (Held-out), `0.987` (Unseen bowties), and `0.268` (Process shift); `Window search` obtains `0.909`, `0.955`, and `0.279`; `Robust CNN` keeps `p10 = 0.219` and Moffat transfer `0.727`.
- **Analytic controls under joint stress.** `Analytic prior` achieves mean IoU `0.467` and `Analytic refine` reaches `0.528` with p10 `0.162`. The `Robust CNN` leads analytic refinement by `+0.013` mean IoU (95% paired layout-bootstrap interval `[+0.005, +0.021]`), with p10 `0.227`. [Paired audit](../results/robustness_paired.csv)
- **Ablation insight**: Isolating `Analytic prior` (`0.744` Held-out, `0.877` Bowties) shows that context-normalized analytic seeding accounts for the jump from `Physics 35` (`0.320`), while the 1,505-parameter `Nominal CNN` adds `+0.159` IoU and `Hybrid + window` pushes fidelity to `0.924` / `0.987`.

---

## 4. Failure Analysis

Visualizations of target, planned dose, developed pattern, and missed/unintended error maps are provided in [results/inverse_examples.png](../results/inverse_examples.png) and [results/failure_diagnostics.png](../results/failure_diagnostics.png).

- **Worst official case (`Hybrid + window`)**: `rings 103` under `Process shift` (`IoU = 0.000`, `731/731` missed target pixels, `0` unintended pixels, `0` cap-saturated dose pixels; nominal IoU on the same layout is `0.879`). Four of the 12 shifted layouts have IoU 0 (`lines 103`, `dots 100`, `dots 103`, `rings 103`). Three develop nothing; `lines 103` develops a pattern that does not overlap its target.
- **Isolated vs. combined decomposition (`results/failure_decomposition.csv`)**:
  - `Nominal`: IoU `0.879` (in-target peak `1.230`)
  - `Gain only` (`0.87`): IoU `0.293` (peak `1.070`)
  - `Core only` (`1.35 nm`): IoU `0.296` (peak `1.049`)
  - `Drift only` (`+1.0 nm` in $x$, `+0.5 nm` in $y$): IoU `0.313` (peak `1.217`, `459` unintended pixels)
  - `Gain + core` at nominal alignment: IoU `0.000` (global peak `0.913`)
  - `Combined`: IoU `0.000` (in-target peak `0.909`, global peak `0.913 < 1.0`)
- **Observed failure.** Gain loss and core broadening at nominal alignment were already sufficient to keep the global peak at `0.913`, below the development threshold of `1.0`. Under the combined shift, `Robust CNN` achieved IoU `0.227` on the same ring. These measurements describe the tested doses and perturbations.
- **Follow-up interventions.** In the stress-coverage trial, no candidate for `rings 103` within a `0.12` nominal-IoU budget developed part of the target in all nine stress-corner scenarios. Maps that did lost `0.25` to `0.7` nominal IoU, for example coverage `0.48` at nominal `0.575`. Re-planning for the measured process restored the ring (IoU `0.717`, or `0.519` with measurement errors), but it uses knowledge of the shifted process. [Margin assessment](../results/margin_trial/ASSESSMENT.md) · [Rings 103 decomposition](../results/margin_trial/failure_decomposition.csv)

---

## 5. Data Use

- **Provenance.** The participant team began its project work after the December 15, 2026 opening. Kenan Elibol authored the upstream benchmark and v2.0 engine. [Upstream license](../challenge/UPSTREAM_LICENSE.txt)
- **Training sources**: 100% procedurally generated synthetic layouts (`lines`, `dots`, `rings`, seeds `0–95`, 288 masks) from the pinned official `geometry()` generator. No external training data were used.
- **No tuning on the public test splits or the exact public shift**: All early stopping, refinement budgets, and window-policy weights were selected exclusively on disjoint validation layouts (`1000–1011`, `1200–1207`) and local validation processes distinct from the public shifted scoring condition (`dx=4, dy=0, gain=0.87, core=1.35`). `bowtie` geometries were never used during training or hyperparameter selection. The planning window that ranks candidates does contain a stress scenario close to the public shift (`gain=0.88, core=1.342, fraction=0.20`, same drift), as one of eight symmetric drift directions. Process-shift results therefore describe performance inside the planned range. The independent compound shift and the joint audit cover other conditions.
- **Additional held-out confirmation**: Beyond the three official splits, we report fresh untouched layouts (`700–707`, `900–907`, `1300–1307`, `1400–1407`), an independent compound process shift, 24 joint LHS perturbations, and a Moffat-core PSF sensitivity check.
- **Experimental resist records**: Published PMMA/Si and HSQ/Si records from `twinlitho_resists/parameters.csv` are used strictly in the preserved calibration exercises (`30 keV` PMMA 40 nm window halo capture `3.18e-5`; cold/warm ratio `2.727`; HSQ two-line fit hits upper bound `sigma = 20.00 nm` and predicts `0.00 nm` for a `6.30 nm` measured dot).

---

## 6. TwinLitho v2.0 Digital Twin Extension

- **Exported files (`results/v2/`)**:
  - [Inverse prediction](../results/v2/inverse.json), serialized and reimported using `twinlitho_workflows.load_result`.
  - Forward simulation from the reimported dose map: [results/v2/forward.json](../results/v2/forward.json) (`bowtie 205`, `Hybrid + window`, planned v2.0 IoU `0.9624`).
  - Virtual execution result (`TwinLitho.three-modes.v1`): [results/v2/virtual_result.json](../results/v2/virtual_result.json) (round-trip verified with `twinlitho_workflows.load_result`).
  - Virtual recipes (`TwinLitho.virtual-recipe.v1`, JSON + CSV): `raster_direct`, `raster_compensated`, `serpentine_direct`, and selected `serpentine_compensated`.
- **Virtual instrument assumptions**: `SEM PMMA/Si`, `30 keV`, `2.0 nm` probe FWHM (`effective_core = 1.390 nm`), `threshold = 300 µC/cm²`, `current = 10 pA`, `tick = 0.005 µs`, `min_dwell = 0.010 µs`, `max_dwell = 0.300 µs`, `settle = 0.120 µs`, `blank_during_move = True`.
- **Drift estimation & compensation**: Linear drift estimated from 7 noisy pre-write fiducials (`fiducial_rmse = 0.0088 nm`), evaluated under an out-of-sample drift trajectory containing an unmodeled nonlinear sinusoidal excursion during writing. Sub-half-tick numerical dust from Nesterov least-squares pre-compensation is zeroed prior to quantization so `skipped` reports only genuinely min-dwell-limited shots (`44`, down from `1,841` raw numerical residuals, with zero change to written commands).

| Recipe | Dose RMSE | Target IoU | Plan Transfer IoU | Duration (µs) | Blanked travel (nm) | Shots | Skipped | Clipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raster_direct` | 0.4227 | 0.822 | 0.822 | 293.57 | 2,479 | 1,017 | 20 | 0 |
| `raster_compensated` | 0.1051 | 0.956 | 0.991 | 291.92 | 2,394 | 985 | 41 | 0 |
| `serpentine_direct` | 0.4232 | 0.821 | 0.821 | 293.57 | 1,308 | 1,017 | 20 | 0 |
| **`serpentine_compensated`** | **0.1067** | **0.956** | **0.991** | **291.85** | **1,220** | **985** | **44** | **0** |

- **Limitations.** All digital-twin metrics come from simulation. The `estimated_us` field uses fixed per-point settling and excludes physical deflector slew/flyback time (which is why `raster` and `serpentine` show nearly identical drift RMSE here, whereas blanked travel distance `total_move_nm` demonstrates serpentine's **49.0% deflection travel reduction**).

- **Paired holdout.** On 12 fresh layouts and three prespecified drift profiles, compensation improved IoU in **36/36** paired serpentine trials. Median gain was **+0.182** and the smallest gain was **+0.107**. The direct serpentine recipe gives IoU `0.9624` under quantization with zero additional trajectory drift, on the same instrument settings. [Paired trials](../results/virtual_audit_pairs.csv) · [Summary](../results/virtual_audit_summary.csv)

## 7. Architecture and Selector Decisions

The supplementary comparisons evaluate local attention, a multiscale CNN, spectral features, and frozen DINO encoders. The predefined balanced decision rule selected Multiscale CNN at 3.2 ms in the original confirmation. Hybrid + window led the official nominal splits and remains the submitted method. [Overall assessment](../results/overall_trial/ASSESSMENT.md) | [Experiment commands](../experiments/README.md)

The frozen selector trial used 48 fresh layouts and 24 new joint perturbations for each of two independent seeds. It slightly improved mean and p10 stress IoU, but exceeded the nominal loss budget in multiple families and missed the target p10 improvement. The submitted configurations use the validated CNNs and the original selection policy. [Trial outcomes](../results/selector_trial.json)

The stress-coverage trial tested three interventions that act only when the Hybrid + window choice leaves a stress-corner scenario with too little of the target: reselection, uniform dose scaling, and simulator-guided spatial refinement, each within a `0.12` nominal-IoU budget. On the selector trial's fresh layouts and perturbations, every arm missed the p10, per-family nominal, and latency gates on both seeds, and the official splits were unchanged (`3/12` missing contours under shift). Re-planning for a measured process raised shifted IoU from `0.276` to `0.867` with `0/12` missing contours, or to `0.599` with combined measurement errors. This supports pre-write process calibration. It is not a benchmark entry because it uses knowledge of the shifted process. [Margin assessment](../results/margin_trial/ASSESSMENT.md) · [Trial outcomes](../results/margin_trial/trial.json) · [Recalibration ceiling](../results/margin_trial/recalibration_summary.csv)
