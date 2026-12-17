# Spectral CNN assessment

The Robust CNN had the highest mean IoU among the direct predictors in the fresh stress audit. Hybrid + window led the nominal splits in the primary submission.

## Context

LithoBench includes over 120,000 clips for optical simulation and mask optimization. OptiCo reports IoU for optical forward simulation and edge placement error, process variation band, and mean squared error for inverse mask optimization. FineWare predicts an electron dose for a target and scores the developed shape under gain, scattering, and drift variation. This ablation adapts a Fourier operator to the TwinLitho EBL simulator using two low-frequency Fourier blocks and a native-resolution path. [LithoBench](https://proceedings.neurips.cc/paper_files/paper/2023/hash/604b9fa9e1c16284e6517d923cf9ff20-Abstract-Datasets_and_Benchmarks.html) · [OptiCo](https://openaccess.thecvf.com/content/CVPR2026/papers/Son_Optical_Diffraction-based_Convolution_for_Semiconductor_Lithography_CVPR_2026_paper.pdf) · [Fourier operators in lithography](https://arxiv.org/abs/2207.04056)

## Results

IoU averages the two training seeds. The fresh audit uses 48 disjoint masks and 24 new joint perturbations. Both refined variants use the same objective and 14 optimization steps.

| Method | Held-out layouts | Bowties | Official shift | Fresh stress mean | Fresh stress p10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 0.827 | 0.962 | 0.264 | 0.564 | 0.272 |
| Spectral CNN | 0.817 | 0.915 | 0.274 | 0.550 | 0.268 |
| Robust CNN + 14 steps | 0.886 | 0.987 | 0.256 | 0.562 | 0.246 |
| Spectral CNN + 14 steps | 0.888 | 0.985 | 0.243 | 0.561 | 0.239 |

- On official bowties, the Spectral CNN gained 0.011 with seed 321 and lost 0.105 with seed 821. The official shift difference moved from −0.013 to +0.032.
- The direct Spectral CNN's fresh stress differences were +0.001 and −0.028 relative to the Robust CNN. The paired 95% interval for seed 821 was [−0.034, −0.023].
- After refinement, mean differences under fresh stress were within 0.001 in magnitude for seed 321 and −0.003 for seed 821. Refinement narrowed the nominal fidelity difference.

The Spectral CNN uses 7,505 parameters and the original CNN uses 1,505. Both use 288 training masks, 36 validation masks, 18 epochs, and the same checkpoint selection rule. The fresh audit masks were kept outside checkpoint selection. The findings cover the two training seeds and the layout generator and process model used in this trial.

[Commands](../../experiments/README.md) · [Benchmark](benchmark_summary.csv) · [Fresh audit](fresh_audit_summary.csv) · [Paired results](paired_differences.csv) · [Protocol](protocol.json)
