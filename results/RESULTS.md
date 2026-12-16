# TwinLitho 3.21 · Results Summary

## Official Benchmark Highlights

- **Held-out layouts** · `Hybrid` IoU 0.888 (35.7 ms), `Window search` 0.901 (9.6 ms), `Hybrid + window` 0.924 (47.1 ms).
- **Unseen bowties** · `Hybrid` IoU 0.987 (36.5 ms), `Window search` 0.955 (9.7 ms), `Hybrid + window` 0.987 (47.4 ms).
- **Process shift** · `Hybrid` IoU 0.257 (35.7 ms), `Window search` 0.272 (9.6 ms), `Hybrid + window` 0.276 (47.1 ms).

## Independent Robustness Audit (32 layouts)

| Method | Nominal | Joint mean | Joint p10 | IoU = 0 | Moffat PSF |
| --- | --- | --- | --- | --- | --- |
| Physics 35 | 0.422 | 0.316 | 0.000 | 35.3% | 0.290 |
| Analytic prior | 0.765 | 0.467 | 0.000 | 10.5% | 0.495 |
| Analytic refine | 0.924 | 0.528 | 0.162 | 3.4% | 0.718 |
| Nominal CNN | 0.899 | 0.514 | 0.173 | 3.1% | 0.624 |
| Robust CNN | 0.847 | 0.542 | 0.227 | 1.6% | 0.741 |
| Hybrid | 0.903 | 0.535 | 0.188 | 2.7% | 0.718 |
| Window search | 0.919 | 0.525 | 0.162 | 3.6% | 0.660 |
| Hybrid + window | 0.949 | 0.520 | 0.123 | 5.2% | 0.643 |

## Official Baselines, Failure Case, and Digital Twin

- **Held-out layouts** · `Hybrid + window` IoU 0.924 (47.1 ms) and `Window search` IoU 0.901 (9.6 ms), vs. `Physics 35` 0.320 (32.9 ms) and `Uniform` 0.129. Paired gain over `Physics 35`: +0.605 (95% stratified bootstrap CI [+0.467, +0.748]).
- **Unseen bowties** · `Hybrid + window` IoU 0.987 (47.4 ms) and `Window search` IoU 0.955 (9.7 ms), vs. `Physics 35` 0.795 (33.2 ms) and `Uniform` 0.652. Paired gain over `Physics 35`: +0.192 (95% stratified bootstrap CI [+0.190, +0.193]).
- **Process shift** · `Hybrid + window` IoU 0.276 (47.1 ms) and `Window search` IoU 0.272 (9.6 ms), vs. `Physics 35` 0.082 (32.9 ms) and `Uniform` 0.003. Paired gain over `Physics 35`: +0.194 (95% stratified bootstrap CI [+0.108, +0.275]).
- **Ablation isolation (Held-out)** · `Analytic prior` (0 parameters, 0 steps) achieves IoU 0.744, and the 1,505-parameter `Nominal CNN` adds +0.159 IoU in 2.2 ms.

### Robustness and failure analysis

- **Physics 35** · Process-shift IoU 0.082 (drop 0.238 vs. nominal; missing contours 6/12).
- **Analytic prior** · Process-shift IoU 0.190 (drop 0.554 vs. nominal; missing contours 4/12).
- **Nominal CNN** · Process-shift IoU 0.241 (drop 0.662 vs. nominal; missing contours 3/12).
- **Robust CNN** · Process-shift IoU 0.274 (drop 0.543 vs. nominal; missing contours 0/12).
- **Hybrid** · Process-shift IoU 0.257 (drop 0.632 vs. nominal; missing contours 3/12).
- **Window search** · Process-shift IoU 0.272 (drop 0.630 vs. nominal; missing contours 2/12).
- **Hybrid + window** · Process-shift IoU 0.276 (drop 0.648 vs. nominal; missing contours 3/12).

On unseen bowties, `Hybrid + window` exposed 2.1% of critical central-gap pixels with 0/8 bridged cavities (4-connectivity).

The worst official case by the missed-pixel tie-break for `Hybrid + window` was **rings 103** (Process shift). Its IoU fell from 0.879 to 0.000, with 731/731 missed target pixels and 0 unintended pixels. The global peak stayed below the development threshold (0.913 vs. 1.0). `Robust CNN` reached IoU 0.227 on the same shifted target.

### Virtual digital twin execution (v2.0)

The reimported inverse plan had forward IoU 0.9624. The direct quantized recipe had IoU 0.9624 at zero additional trajectory drift.

Along the **serpentine** trajectory, fiducial-based drift compensation reduced delivered dose RMSE from 0.4232 to 0.1067 and raised developed IoU from 0.821 to 0.956 (skipped min-dwell points: 44, clipped: 0). The exported recipe **serpentine_compensated** was selected before viewing ground-truth drift via fiducial-predicted RMSE. Across scan orders, serpentine reduced blanked beam deflection travel by 49.0% compared to raster (1220 nm vs. 2394 nm).

### Paired held-out virtual executions

| Change (positive favors compensation) | Pairs | Improved | Regressed | Median | Worst |
| --- | --- | --- | --- | --- | --- |
| IoU_gain | 36 | 36 | 0 | +0.182 | +0.107 |
| RMSE_reduction | 36 | 36 | 0 | +0.529 | +0.287 |
