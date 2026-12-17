# Frozen DINOv2 ViT-S/14 assessment

The frozen DINOv2 model slightly improved mean IoU on nominal held-out layouts relative to the Robust CNN. The Robust CNN performed better on bowties, under the official shift, and in the lower tail of the stress audit. Hybrid + window led the nominal splits in the primary submission. [Primary benchmark](../benchmark_summary.csv)

## Results

Quality statistics average seeds 321 and 821. Times are medians per layout on the nominal split, using one CPU thread and three warmed predictions per model and layout.

| Model | Held-out layouts | Bowties | Official shift | Mean stress | Stress p10 | Moffat PSF | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 0.827 | 0.962 | 0.264 | 0.542 | 0.223 | 0.734 | 2.3 |
| Local attention (Swin-style) | 0.838 | 0.966 | 0.266 | 0.535 | 0.206 | 0.701 | 5.6 |
| DINOv2 ViT-S/14 + CNN | 0.836 | 0.952 | 0.246 | 0.539 | 0.211 | 0.726 | 99.6 |
| Random ViT-S/14 + CNN | 0.837 | 0.966 | 0.250 | 0.537 | 0.209 | 0.694 | 99.5 |

- The DINOv2 models gained 0.009 nominal IoU over the Robust CNN, with paired intervals that include zero for both seeds. Mean differences on bowties and the official shift were −0.010 and −0.018, respectively. Stress p10 decreased for both seeds. DINOv2 took approximately 44 times as long.
- Relative to its random control, DINOv2 gained 0.032 under the Moffat PSF and 0.002 under joint stress. Both intervals for joint stress include zero. DINOv2 lost 0.014 on official bowties.
- DINOv2 had higher mean stressed IoU than local attention for both seeds. Local attention did better on bowties and the official shift at lower inference cost.

## Protocol

The [pinned DINOv2 checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) has 22,056,576 frozen parameters, with 7,697 trainable parameters in the convolutional head. The aligned mask is replicated across three channels and resized to 224 × 224 without cropping. Tokens on the 16 × 16 grid accompany the five native-resolution physical channels. The random control shares the architecture and head and freezes the encoder at initialization seed 611.

Each head trains for 18 epochs on 288 masks with 36 for checkpoint selection. Evaluation uses the official splits, the additional splits, and the 32-layout, 24-scenario audit. Timed inference includes preprocessing, encoding, fusion, and dose prediction. Training uses cached encoder features. Adoption required a p10 gain of at least 0.030, maintenance of mean stressed IoU, a nominal loss of at most 0.010, zero extra bridges, and at most 10 ms per layout. Both seeds fell short on p10, mean stressed IoU, and latency.

[Commands](../../experiments/README.md) · [Benchmark](benchmark_summary.csv) · [Audit](audit_summary.csv) · [Paired results](paired_differences.csv) · [Protocol](protocol.json) · [Adoption criteria](decision.json)
