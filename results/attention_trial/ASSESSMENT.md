# Local attention assessment
Windowed attention improved nominal fidelity for both seeds. The Robust CNN achieved better lower-tail fidelity under joint perturbations and lower inference latency.

## Results

The table averages seeds 321 and 821. Quality columns report mean IoU, except for p10. CPU time is the median per layout on the nominal split, using one thread.

| Model | Parameters | Held-out layouts | Bowties | Official shift | Mean stress | Stress p10 | Moffat PSF | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 1,505 | 0.827 | 0.962 | 0.264 | 0.542 | 0.223 | 0.734 | 2.10 |
| Local attention (Swin-style) | 5,673 | 0.838 | 0.966 | 0.266 | 0.535 | 0.206 | 0.701 | 5.50 |
| Multiscale CNN | 6,081 | 0.858 | 0.966 | 0.254 | 0.530 | 0.201 | 0.703 | 2.93 |

- Local attention improved by 0.011 on held-out layouts and 0.005 on bowties relative to the Robust CNN. On the official shift, the gains were about 0.002 for both seeds, with paired intervals that include zero.
- On 32 independent layouts under 24 joint perturbations, stress p10 fell by 0.019 and 0.016 for the individual seeds. Local attention took 2.6 times as long as the Robust CNN.
- The Multiscale CNN led on nominal layouts and nearly tied local attention on bowties. Local attention had higher mean stressed IoU than the multiscale control for both seeds. The Robust CNN led on this measure.

## Protocol

Two alternating shifted 5 × 5 attention blocks operate on a 40 × 40 grid, with a full-resolution convolutional skip connection. The multiscale control replaces attention with grouped convolutions and has a similar parameter count. The models share the five input channels, analytic prior, 288 training masks, and physics loss. The experimental models used 18 CPU epochs, batches of 12, and 36 validation masks for checkpoint selection. The frozen Robust CNN was scored in the same environment. Timings use five warmed predictions per layout. Paired intervals resample layouts within each family with the simulated conditions fixed.

Adoption required an increase of 0.030 in p10, maintenance of mean stressed IoU, nominal loss of at most 0.010 per split, zero additional bridges, and at most 10 ms per layout. Both seeds met the nominal, bridge, and latency criteria and fell short on p10 and mean stressed IoU.

[Commands](../../experiments/README.md) · [Benchmark](benchmark_summary.csv) · [Audit](audit_summary.csv) · [Paired results](paired_differences.csv) · [Adoption criteria](decision.json)
