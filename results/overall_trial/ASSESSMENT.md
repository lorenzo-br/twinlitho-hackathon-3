# FineWare model comparison

**The balanced protocol selected Multiscale CNN.** It achieved utility 0.6710, quality 0.6743, and a weighted median latency of 3.2 ms per layout on one CPU thread.

Window search attained the highest utility (0.6747). The protocol favored Multiscale CNN on latency within the specified performance tolerances.

We screened 28 methods and advanced 16 to independent confirmation. Confirmation used 80 layouts with 32 perturbations and 40 layouts with 20 more severe perturbations. Both primary seeds were scored on both partitions. [Protocol](../../docs/OVERALL_PROTOCOL.md)

## Confirmation results

| Method | Nominal IoU | Novel IoU | Stress IoU | Stress p10 | Alternate PSF | CPU ms | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Window search | 0.903 | 0.958 | 0.525 | 0.178 | 0.786 | 9.8 | 0.6747 |
| Nominal CNN | 0.890 | 0.942 | 0.509 | 0.181 | 0.759 | 2.5 | 0.6717 |
| Multiscale CNN | 0.852 | 0.957 | 0.521 | 0.207 | 0.804 | 3.2 | 0.6710 |
| Hybrid + window | 0.934 | 0.984 | 0.518 | 0.146 | 0.786 | 46.9 | 0.6710 |
| Analytic refine | 0.892 | 0.976 | 0.525 | 0.182 | 0.827 | 33.9 | 0.6684 |
| Robust CNN | 0.822 | 0.949 | 0.528 | 0.223 | 0.814 | 2.4 | 0.6678 |
| Expanded window | 0.904 | 0.968 | 0.520 | 0.160 | 0.780 | 29.6 | 0.6643 |
| Spectral CNN | 0.819 | 0.929 | 0.521 | 0.226 | 0.805 | 3.5 | 0.6577 |
| Expanded ensemble | 0.808 | 0.947 | 0.526 | 0.219 | 0.838 | 9.4 | 0.6532 |
| Random ViT-S/14 + CNN | 0.835 | 0.963 | 0.520 | 0.207 | 0.796 | 102.8 | 0.6416 |
| Expanded robust refinement | 0.807 | 0.944 | 0.535 | 0.226 | 0.834 | 71.1 | 0.6413 |
| Physics Dice | 0.831 | 0.949 | 0.525 | 0.162 | 0.770 | 94.6 | 0.6315 |
| Physics 35 | 0.329 | 0.720 | 0.333 | 0.000 | 0.361 | 32.6 | 0.3404 |
| ML + refine 5 | 0.234 | 0.652 | 0.289 | 0.000 | 0.293 | 5.3 | 0.2949 |
| ML | 0.174 | 0.611 | 0.274 | 0.000 | 0.301 | 0.6 | 0.2715 |
| Uniform | 0.118 | 0.489 | 0.185 | 0.000 | 0.181 | 0.0 | 0.1979 |

[Quality-latency chart](pareto.png) | [Full ranking](ranking.csv) | [Results by family](family_breakdown.csv)

## Paired comparisons and sensitivity

- Compared with Hybrid + window, utility differed by **+0.00005**, with a paired 95% interval from −0.00484 to +0.00824.
- Compared with Robust CNN, utility differed by **+0.00325**, with a paired 95% interval from −0.00071 to +0.00688.
- Compared with Window search, utility differed by **−0.00369**, with a paired 95% interval from −0.00697 to −0.00005.
- Across 16 combinations of weights and latency cost, the protocol selected Robust CNN in 6 cases, Analytic refine in 5 cases, Hybrid + window in 3 cases, Multiscale CNN in 1 cases, Nominal CNN in 1 cases.
- Third-seed utilities were Multiscale CNN 0.6771, Window search 0.6734, Hybrid + window 0.6708, Robust CNN 0.6656.

[Paired intervals](paired_intervals.csv) | [Sensitivity](ranking_sensitivity.csv) | [Third seed](third_seed_ranking.csv)

## Official splits and virtual execution

| Method | Held-out layouts | Bowties | Official shift | Compensated IoU | Virtual p10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multiscale CNN | 0.858 | 0.966 | 0.254 | 0.775 | 0.457 |
| Window search | 0.905 | 0.955 | 0.275 | 0.745 | 0.314 |
| Hybrid + window | 0.929 | 0.987 | 0.272 | 0.740 | 0.108 |
| Robust CNN | 0.827 | 0.962 | 0.264 | 0.793 | 0.468 |

We simulated 72 compensated writes per method using matched drift trajectories within each pair. Inference latency excludes virtual execution. The recipe files record dwell and quantization constraints. The virtual IoU difference between the Robust CNN and the hybrid had a paired 95% interval from −0.004 to +0.117, obtained by resampling the 12 layouts within families.

[Supplementary benchmark CSV](benchmark.csv) | [Detailed official metrics](official_summary.csv) | [Virtual executions](virtual_pairs.csv) | [Example recipes](recipes)

## Submission decision

Hybrid + window led nominal fidelity with IoU 0.929 on official held-out layouts and 0.987 on bowties. The inverse-dose benchmark is the primary challenge task. The virtual extension characterizes the method under simulated drift. [Challenge brief](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)

Window search reached 0.905 on nominal layouts and 0.275 under the official shift. The balanced selection rule preferred Multiscale CNN. In compensated virtual writes, the Robust CNN reached mean IoU 0.793 and had the highest p10 among the finalists.

For dots under severe perturbations, the rate of zero IoU was 8.8% for the Robust CNN and 21.9% for the hybrid. [Results by family](family_breakdown.csv)

## DINO transfer on 90 additional layouts

The transfer trial used new masks and conditions, two seeds, and the same head architecture with frozen encoders. The random ViT-S/16 uses the 224-pixel resolution of the main DINOv3.

| Method | Nominal IoU | Novel IoU | Stress IoU | Stress p10 | CPU ms | Utility |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window search | 0.904 | 0.960 | 0.528 | 0.208 | 21.6 | 0.6752 |
| Hybrid + window | 0.941 | 0.984 | 0.522 | 0.172 | 92.9 | 0.6737 |
| Multiscale CNN | 0.857 | 0.955 | 0.524 | 0.229 | 6.5 | 0.6713 |
| Robust CNN | 0.829 | 0.948 | 0.530 | 0.248 | 4.4 | 0.6700 |
| Random ViT-S/16 224 + CNN | 0.827 | 0.959 | 0.529 | 0.241 | 175.1 | 0.6429 |
| Random ViT-S/14 + CNN | 0.839 | 0.965 | 0.523 | 0.231 | 219.5 | 0.6422 |
| DINOv2-S/14 + CNN | 0.834 | 0.921 | 0.533 | 0.243 | 221.6 | 0.6378 |
| DINOv3-S/16 224 + CNN | 0.828 | 0.930 | 0.522 | 0.245 | 175.4 | 0.6358 |
| DINOv3-S/16 128 + CNN | 0.827 | 0.906 | 0.510 | 0.237 | 71.7 | 0.6316 |

DINOv3 at 224 pixels reached stressed p10 0.245 and utility 0.6358. The random control reached utility 0.6429. At 128 pixels, latency fell to 71.7 ms and novel-geometry IoU fell from 0.930 to 0.906. The rule selected Multiscale CNN with utility 0.6713 at 6.5 ms.

[Paired intervals](dino_transfer/paired_intervals.csv) | [Official metrics](dino_transfer/official_summary.csv)

## Limits

The ranking depends on the decision weights. Confirmation uses distinct synthetic masks and held-out process conditions within the specified families and simulator. The intervals describe variability in these trials. The v2.0 demonstration uses a virtual instrument.

[Reproduction commands](../../experiments/README.md)
