# Adaptive virtual recipe selection

Previewing both candidate recipes selected the Robust CNN in 119 of 240 simulated cases and achieved mean delivered IoU of 0.867. The fixed Robust CNN reached 0.854 and the fixed Hybrid + window reached 0.836. The estimated gain was 0.012 relative to the fixed CNN (paired 95% interval 0.003 to 0.022) and 0.030 relative to the hybrid (0.019 to 0.043).

## Selection from pre-write measurements

The prototype generates a dose and a quantized recipe for each method. Using fiducial-based drift estimates, it forecasts the delivered dose and scores the developed shape in five cases around the estimated effective dose and scattering. The score weights the mean at 60% and the worst case at 40%. It selects the Robust CNN when its predicted advantage is at least 0.01. The threshold was fixed before the second virtual trial. The simulated true trajectory and process parameters are used only for final evaluation.

| Method | Delivered IoU | Delivered p10 | Median CPU planning time |
| --- | ---: | ---: | ---: |
| Hybrid + window | 0.836 | 0.693 | 128 ms |
| Robust CNN | 0.854 | 0.718 | 81 ms |
| Dose and PSF threshold | 0.848 | 0.717 | 106 ms |
| Forecast-based selection | **0.867** | **0.732** | 220 ms |

The test crosses 12 layouts, 10 conditions, and two training seeds. The paired bootstrap resamples layouts within families and conditions within regimes, with seeds fixed. All methods use the same fiducial tracking and compensation. Planning time includes dose generation and recipe preparation. Forecast-based selection also includes both previews. [Per-condition scores](forecast_pairs.csv) · [Forecast summary](forecast_summary.csv)

## Threshold-based selection

The first trial calibrated a threshold on 40 layouts and confirmed it on 80 more. With standard measurement noise, the combination of effective dose, scattering, and drift increased stress p10 from 0.066 to 0.140 and reduced mean inference time from 44.7 to 19.5 ms. The mean gain was 0.003 IoU (paired interval −0.003 to +0.008). With double the noise, mean IoU was 0.633 for the threshold and 0.638 for the fixed hybrid. In the first virtual write, the dose and PSF threshold also scored below the fixed methods. [Confirmation](summary.csv) · [First virtual trial](virtual_summary.csv)

## Scope

The forecast selector is an optional TwinLitho v2.0 demonstration. Physical deployment would depend on the quality of drift, scattering, and effective-dose estimates and on the cost of planning both recipes. Fiducials can track drift, beam current contributes to dose, and resist response and scattering require process characterization. The official benchmark supplies nominal inputs, including for shifted evaluation. It uses Hybrid + window. Without valid measurements, the threshold selector falls back to the hybrid. [EBL calibration procedures](https://ebeam.wnf.uw.edu/ebeamweb/doc/exp/exp/paths.html) · [Challenge brief](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md) · [Commands](../../experiments/README.md)
