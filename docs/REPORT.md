# FineWare — Participant Submission Report

This report follows the outline specified in `TwinLitho/docs/SUBMISSION.md`. **The primary method is `Exact window, fast hybrid`, described and scored in [Section 8](#8-exact-dose-design-primary-method).** Sections 1 to 7 document the baselines and the earlier methods, led by `Hybrid + window`. [Section 9](#9-closed-loop-planning-in-unknown-processes) covers calibration experiments outside the official benchmark.

The results in Sections 1 to 7 come from the seed 321 replay and are documented in `results/benchmark.csv`, `results/benchmark_summary.csv`, `results/robustness_summary.csv`, `results/failure_decomposition.csv`, `results/virtual_summary.csv`, and `results/run_metadata.json`.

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
  python -m experiments.exact_trial --output results_replay/exact_trial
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

The supplementary comparisons evaluate local attention, a multiscale CNN, spectral features, and frozen DINO encoders. The predefined balanced decision rule selected Multiscale CNN at 3.2 ms in the original confirmation. Hybrid + window led the official nominal splits in that comparison and was the submitted method before the exact planner. [Overall assessment](../results/overall_trial/ASSESSMENT.md) | [Experiment commands](../experiments/README.md)

The frozen selector trial used 48 fresh layouts and 24 new joint perturbations for each of two independent seeds. It slightly improved mean and p10 stress IoU, but exceeded the nominal loss budget in multiple families and missed the target p10 improvement. The Hybrid + window configuration keeps the validated CNNs and the original selection policy. [Trial outcomes](../results/selector_trial.json)

The stress-coverage trial tested three interventions that act only when the Hybrid + window choice leaves a stress-corner scenario with too little of the target: reselection, uniform dose scaling, and simulator-guided spatial refinement, each within a `0.12` nominal-IoU budget. On the selector trial's fresh layouts and perturbations, every arm missed the p10, per-family nominal, and latency gates on both seeds, and the official splits were unchanged (`3/12` missing contours under shift). Re-planning for a measured process raised shifted IoU from `0.276` to `0.867` with `0/12` missing contours, or to `0.599` with combined measurement errors. This supports pre-write process calibration. It is not a benchmark entry because it uses knowledge of the shifted process. [Margin assessment](../results/margin_trial/ASSESSMENT.md) · [Trial outcomes](../results/margin_trial/trial.json) · [Recalibration ceiling](../results/margin_trial/recalibration_summary.csv)

## 8. Exact Dose Design (Primary Method)

`Exact window, fast hybrid` is the submitted method for the inverse-dose task. A CNN proposes a dose, a short solver run finishes it through the simulator, and a certificate checks the nominal pattern. `Exact window` is the same planner without the CNN. The `balanced` and `robust` settings are declared alternatives that give up some nominal accuracy for tolerance.

### Nominal pattern as a convex problem
With $A$ the nominal exposure operator, the target $Y$ develops exactly when $A(D) \ge 1$ on $Y$ and $A(D) < 1$ elsewhere, with $0 \le D \le 4$. $A$ is linear, so the feasible doses form a convex set. We maximize the worst signed slack
$$m(D) = \min_i\, (2Y_i - 1)\,(A(D)_i - 1)$$
by log-sum-exp continuation. Any dose with $m(D) > 0$ under the official simulator has nominal IoU exactly 1, so each result carries its own certificate. A negative result from the solver does not prove that a pattern is infeasible. The certificate is a property of the simulator, not of a physical exposure. [Planner](../experiments/exact_dose.py)

### Process window
Many doses satisfy these constraints. A second stage maximizes the expected soft IoU over a process range while a barrier holds the nominal margin. Gain only scales exposure and integer drift only translates the developed map, so one convolution per scattering kernel scores every combination: 6 kernels × 5 gains × 25 drifts give 750 scenarios. The balanced and robust settings replace the barrier with a nominal weight of 0.35 or 0.15.

### CNN warm start
`StartCNN` (89,001 parameters) uses the same five input channels as `DoseCNN` and trains without dose labels on the planner's own objective. Training used 2,088 generated lines, dots, and rings (seeds `0–95` and `10000–10599`) and no bowties. At inference, 40 solver steps follow the network. If the certificate fails, the planner adds up to three 40-step blocks and then falls back to the full planner. The fallback was not needed on the validation layouts. [Implementation](../experiments/exact_cnn.py)

| Validation layouts (`n = 60`) | Exact | In-range stress IoU | p10 | Median time (ms) |
| --- | ---: | ---: | ---: | ---: |
| CNN alone | 40/60 | 0.430 | 0.008 | 14 |
| CNN + 20 steps | 57/60 | 0.432 | 0.008 | 68 |
| **CNN + 40 steps, certified** | **60/60** | 0.434 | 0.012 | **125** |
| Full planner | 60/60 | 0.440 | 0.032 | 2,775 |

[All step counts](../results/exact_cnn/validation.csv)

### Selection and data use
- Settings were fixed on 60 validation layouts (`1000–1011`, `1200–1207`) before the official splits were scored. The rule was the highest $(2 \cdot \text{nominal} + \text{stress})/3$, which mirrors the two nominal splits and the shifted split. The comparison of candidate settings was made during development and its table is not in the repository.
- The first scoring run stopped on an error in reading the metric names, before any score was shown. The planner was unchanged for the second run. The fast hybrid was added and scored later, after its configuration was frozen on the same validation layouts. Rescoring left the earlier rows unchanged.
- **The planning range contains the public shift.** The planner assumes gain ×0.84–1.13, core ×0.90–1.32, halo ×0.90–1.15, fraction −0.025 to +0.035, and drift of up to 2 px on each axis. These are the joint ranges of `audit.py`. The public shift corresponds to gain ×0.87, core ×1.23, and drift (+2, +1) px, and one planning scenario falls very close to it. The planner receives nominal inputs and no measurement of the shift.
- The joint audit draws from the same ranges, so for these planners it is an in-range test on new layouts. The Moffat kernel is outside the planner's model.

### Results

| Method | Held-out | Bowties | Shift | Missing contours (shift) | IoU 0 (shift) | Audit nominal | In-range stress | p10 | Moffat PSF | Time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid + window (earlier method) | 0.924 | 0.987 | 0.276 | 3/12 | 4/12 | 0.949 | 0.520 | 0.123 | 0.643 | 77.6* |
| Robust CNN (earlier method) | 0.817 | 0.961 | 0.274 | 0/12 | 1/12 | 0.847 | 0.542 | 0.227 | 0.741 | 4.0* |
| **Exact window, fast hybrid** | **1.000** | **1.000** | 0.234 | 4/12 | 5/12 | **1.000** | 0.512 | 0.070 | 0.667 | 132 |
| Exact window | **1.000** | **1.000** | 0.239 | 4/12 | 5/12 | **1.000** | 0.517 | 0.095 | 0.714 | 3,084 |
| Exact window, balanced | 0.964 | 0.996 | 0.294 | 3/12 | 4/12 | 0.970 | 0.536 | 0.172 | 0.709 | 3,038 |
| Exact window, robust | 0.864 | 0.993 | **0.358** | 1/12 | 1/12 | 0.901 | **0.554** | **0.240** | **0.764** | 2,961 |

\* AMD Ryzen 7 5700X, protocol of Section 2. The new planners were timed on an Intel Core i9-13900KF with one thread, one prediction per layout, the median over held-out layouts, and other processes active. An earlier run of Hybrid + window on that Intel processor took 47.1 ms. [Benchmark](../results/exact_trial/benchmark.csv) · [Summary](../results/exact_trial/summary.csv)

- **Certificates.** Both exact planners have a positive margin on all 52 scored layouts. The smallest margin is 0.0046 for `Exact window` and 0.0006 for the fast hybrid. [Certificates](../results/exact_trial/certificates.csv)
- **What was lost.** Hybrid + window is still better than both exact planners under the public shift and is faster than every new planner. The exact planners score IoU 0 on `lines 103`, `dots 100`, `dots 103`, `rings 100`, and `rings 103`.
- **What balances it.** The balanced setting exceeds Hybrid + window on all three official splits. The robust setting recovers part of `rings 103` (IoU 0.306) and has one zero, `dots 103`.

[Nominal examples](../results/exact_trial/figures/examples.png) · [Failure under shift](../results/exact_trial/figures/failure_shift.png) · [Fidelity and robustness](../results/exact_trial/figures/fidelity_robustness.png)

### Sensitivity and processes outside the planning range
Because one planning scenario sits close to the public shift, we re-planned the official layouts with 12 other scenario grids after scoring. The shifted IoU stayed between 0.2384 and 0.2392 for the exact mode, 0.2942 and 0.2949 for balanced, and 0.3505 and 0.3597 for robust. [Grid sensitivity](../results/exact_trial/grid_sensitivity.csv)

A second check used 32 fresh layouts and 48 processes with gain, core, or drift outside the planning range.

| Method | Nominal | Outside-range mean | p10 | IoU = 0 | Change from Hybrid + window (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid + window | 0.959 | 0.411 | 0.000 | 12.3% | |
| Exact window | 1.000 | 0.406 | 0.000 | 10.5% | −0.005 (−0.021 to +0.007) |
| Exact window, balanced | 0.974 | 0.425 | 0.004 | 9.8% | +0.013 (+0.007 to +0.021) |
| Exact window, robust | 0.922 | 0.437 | 0.050 | 6.2% | +0.026 (+0.014 to +0.040) |

The exact mode and Hybrid + window are not distinguishable here. The fast hybrid was not part of these two checks. [Outside-range scores](../results/exact_trial/outside_range.csv) · [Script](../experiments/exact_sensitivity.py)

### Local optima
The nominal stage is convex, and an IoU of 1 cannot be exceeded. The window stage is not convex. On the validation layouts we restarted it from 20 initial doses. Taking the best of 20 for each layout raised the planning objective from 0.4373 to 0.4376 in exact mode, 0.6353 to 0.6370 in balanced mode, and 0.5445 to 0.5461 in robust mode. With robustness as the only objective it rose from 0.5020 to 0.5021, while a search over arbitrary developed masks with scattering ignored found 0.5084. These searches found no much better optimum, but they are not a proof of global optimality. [Mean by start](../results/exact_trial/multistart.csv) · [Script](../experiments/exact_multistart.py)

### Generalization and printability
The max-margin stage certified 1,200 of 1,200 new targets: 60 layouts from each of five groups (lines, dots, rings, bowties, and shapes outside the benchmark families) for each of the four SEM/STEM and PMMA/HSQ presets. [Coverage](../results/printability/coverage.csv)

The same solver maps which gratings can print at nominal conditions. Of 144 cells (line widths of 0.5 to 3 nm and gaps of 0.5 to 5 nm in four presets), 135 have a certified dose. The other nine are open: the solver found no exact dose and the dual bound did not rule one out. All nine have a width or a gap of 0.5 nm, five of them for SEM PMMA/Si. [Limits](../results/printability/limits.csv) · [Script](../experiments/printability.py)

### Planning through the virtual instrument
The v2.0 engine adds the probe width to the scattering core (1.390 nm against 1.1 nm). A plan for the benchmark core is therefore not exact in the twin. On bowtie 205, the compensated serpentine write delivered IoU 0.946 for `Exact window` and 0.956 for Hybrid + window. For a fixed write schedule, deposition under the estimated drift is linear in the commanded dose, so the max-margin program also applies to the whole chain from command to developed pattern.

| Plan (36 paired trials, 12 layouts × 3 drift profiles) | Mean delivered IoU | Worst | Exact |
| --- | ---: | ---: | ---: |
| Hybrid + window, compensated | 0.856 | 0.599 | 0/36 |
| Hybrid + window, effective core, compensated | 0.917 | 0.773 | 0/36 |
| Exact window, effective core, compensated | 0.953 | 0.848 | 0/36 |
| **Exact through the instrument** | **0.973** | **0.895** | **9/36** |

All plans see the same physical drift and use only the pre-write fiducials. [Paired trials](../results/exact_trial/v2/audit_pairs.csv) · [Bowtie 205 metrics](../results/exact_trial/v2/metrics.csv) · [Virtual execution figure](../results/exact_trial/figures/virtual_execution.png) · [Script](../experiments/exact_twin.py)

### Reading fiducials during the write
Pre-write fiducials cannot show how drift bends once writing starts, and that error explains most of the remaining loss. In this experiment, writing pauses for 5 µs at the first row end after each fifth of the calibration span, reads the fiducials, and updates a Gaussian process for the drift. Only the unwritten rows are re-planned, around the charge already deposited.

| Drift information | Audit drifts (36 trials) | Worst | New random drifts (36 trials) | Worst |
| --- | ---: | ---: | ---: | ---: |
| Pre-write fiducials, linear extrapolation | 0.969 | 0.882 | 0.923 | 0.739 |
| Pre-write fiducials, plan for several likely drifts | 0.965 | 0.871 | 0.877 | 0.564 |
| **Reads during the write, mean track** | **0.997** | **0.973** | **0.985** | **0.901** |
| Reads during the write, plan for several likely drifts | 0.995 | 0.945 | 0.979 | 0.868 |
| Drift known exactly | 1.000 | 0.996 | 1.000 | 0.994 |

- The mean gain over extrapolation is 0.028 (95% interval over layouts 0.020 to 0.036) on the audit drifts and 0.062 (0.046 to 0.080) on the random drifts. No trial became worse: 64 of 72 improved and 8 were equal.
- The cost is about five extra reads. Writes were on average 35 µs longer on the audit drifts and 53 µs longer on the random drifts. The reads are extra information, so this is not a like-for-like comparison with the previous table. The planner also differs slightly: it charges a small cost for dose to keep writes short.
- Planning for several likely drifts did not help. The simpler mean track was chosen on six validation layouts, after several revisions, and frozen before both runs. Validation used the same three drift profiles as the audit, so the random drifts are the test on unseen trajectories.

[Audit drifts](../results/exact_trial/v2/drift_audit.csv) · [Random drifts](../results/exact_trial/v2/drift_random.csv) · [Script](../experiments/drift_tracking.py)

### Limits
A single dose map cannot correct an unknown drift, which dominates the remaining loss under shift. Small margins mean that an exact nominal pattern can fail under a modest process error. All results are simulated.

## 9. Closed-Loop Planning in Unknown Processes

**This section is outside the official benchmark**, which gives planners nominal inputs only. Its scores must not be compared with Section 3.

### Simulated worlds
Each world hides its gain, core, halo, halo fraction, and a drift of up to 4 px per axis. Four world types are used: the two-Gaussian model, a long-tailed Moffat core, an astigmatic core, and a rough resist with correlated threshold noise. The planner writes a test pattern and reads a binary image with threshold roughness and 0.5% misread pixels. Tempered sequential Monte Carlo infers the process, with every drift scored by correlation. The dose is then re-planned for samples of the posterior. A flexible beam model adds a tail and astigmatism to the two-Gaussian kernel. [Implementation](../experiments/worlds.py)

Two runs used different worlds and layouts, 40 worlds (10 per type) and 12 layouts each. Values are means over worlds.

| Method | First run | Control run | Control p10 |
| --- | ---: | ---: | ---: |
| No measurement | 0.342 | 0.170 | 0.049 |
| No measurement, average over the prior | | 0.288 | 0.162 |
| 1 test, best fit, two-Gaussian | 0.894 | 0.789 | 0.628 |
| 1 test, flexible beam | 0.920 | 0.817 | 0.745 |
| 2 tests, same pattern, flexible beam | 0.927 | 0.813 | 0.331 |
| **2 tests, fixed second pattern, flexible beam** | | **0.950** | **0.879** |
| 2 tests, adaptive second pattern, flexible beam | 0.975 | 0.952 | 0.862 |
| Known process | 0.987 | 0.979 | 0.909 |

- **First run.** Two tests with an adaptive second pattern exceeded one test by 0.055 (95% interval 0.030 to 0.095) and a repeat of the same pattern by 0.048 (0.027 to 0.086). [Per-layout scores](../results/worlds/confirmation.csv)
- **Control run.** A fixed second pattern that differs from the first matched the adaptive choice: −0.002 (−0.008 to +0.004). The gain comes from using a different second pattern. We do not credit adaptive selection and prefer the fixed pattern. [Summary](../results/worlds/controls_summary.csv) · [Per-layout scores](../results/worlds/controls.csv)
- **Scope.** The hidden processes are drawn inside the filter's prior, and the filter knows the noise levels. The flexible beam was designed for the same kinds of mismatch that the worlds contain. `Known process` ignores resist noise, so it is a reference and not an upper bound in rough-resist worlds. The process stays fixed between the tests and the write.

### Official shifted layouts with a measurement
The same procedure was applied to the 12 shifted layouts, with the public shift as the hidden process and 10 repeats of the resist and reading noise.

| Planner input | Mean IoU | Range over repeats | Worst layout | Missing contours |
| --- | ---: | ---: | ---: | ---: |
| 1 test exposure | 0.907 | 0.868–0.931 | 0.627 | 0 |
| **2 tests, fixed second pattern** | **0.973** | 0.953–0.989 | 0.661 | 0 |
| 2 tests, adaptive second pattern | 0.981 | 0.965–0.992 | 0.838 | 0 |

The fixed pattern is the reported method because the control run chose it before this score was known. These are **not** official process-shift scores. [Scores](../results/worlds/measured_shift.csv) · [Adaptive pattern](../results/worlds/measured_shift_adaptive.csv) · [Script](../experiments/measured_shift.py)

### Related public entries
Other public entries to this challenge report related approaches: [mic3-twinlitho-dose](https://github.com/SakibulIslamSazzad/mic3-twinlitho-dose) anneals a soft-development loss and fits gain, core, and drift from a calibration pattern, [twinlitho-inverse](https://github.com/prathampatil/twinlitho-inverse) uses a margin loss and a calibration print, and [twinlitho-dose-cnn](https://github.com/christian-querrey/twinlitho-dose-cnn) trains a label-free CNN and evaluates a calibration mark. Protocols differ, so we do not rank FineWare against their calibrated scores.
