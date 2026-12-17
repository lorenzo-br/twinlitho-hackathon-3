# FineWare model selection protocol

## Objective

Challenge 3.21 scores per-layout IoU for dose maps planned under nominal conditions. The supplementary comparison tests whether training over a wider process window or refining under several process scenarios improves robustness while preserving nominal detail. It also measures CPU latency and failures in which the developed pattern is empty. [Official challenge brief](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)

The quality score weights nominal lines, dots, and rings at 30%, nominal bowties and composite geometries at 20%, mean stressed IoU at 30%, the 10th-percentile stressed IoU at 15%, and transfer across point-spread functions (PSFs) at 5%. Utility subtracts 0.005 for each latency doubling above 2 ms on one CPU thread. Typical confirmation has a weight of two-thirds and severe confirmation one-third. Among methods within 0.005 utility of the leader, prefer the faster method when its losses are within 0.010 mean stressed IoU, 0.015 stressed p10, and 0.015 novel-geometry IoU. Sensitivity checks include quality alone, higher weights on robustness or fidelity, and a doubled latency cost.

## Candidates

- The four official baselines and FineWare's analytic prior, CNNs, window search, and refined hybrid.
- Local attention, the Multiscale CNN, the spectral operator, and frozen DINOv2 with a random control. Expanded controls use 768 masks and the same wider training window for the width-16 CNN, width-32 CNN, and spectral operator.
- Physics optimization with a convex margin or the fabrication loss, robust refinement from a learned initialization, a portfolio of expanded models, a hybrid with multiple starting points, and adaptive refinement.

The physics comparison uses dose correction and explicitly models process variation. [EBL dose optimization](https://orbit.dtu.dk/en/publications/dose-regularization-via-filtering-and-projection-an-open-source-c/) · [Inverse lithography under process variation](https://personal.hkust-gz.edu.cn/yuzhema/papers/C38-ICCAD2024-PV-ILT.pdf)

## Validation and confirmation

Train on the explicit partitions in [the protocol module](../experiments/overall_protocol.py). Select checkpoints on 48 validation layouts and policies on 30 separate layouts. Screen before evaluating on confirmation data. Advance the leading candidates for utility, fidelity, robustness, and speed, representatives of each method family, and the official baselines. Confirm on 80 masks with 32 conditions and 40 masks with 20 more severe conditions. The layout families include lines, dots, rings, bowties, and composite layouts drawn from four motifs. Screen for duplicate masks by content before scoring. Evaluate transfer to synthetic Moffat and anisotropic PSFs. [EBL point-spread function models](https://iopscience.iop.org/article/10.1088/1361-6528/aec1e7/meta)

Compare model seeds 321 and 821 using paired layouts, and check finalists with seed 1321. Intervals preserve families and shared process conditions. Report IoU, Dice, contour distance, dose, latency, and missing contours for each official split. Replay finalists' v2.0 recipes on the prescribed layouts with matched drift and quantization within each pair. [Overall assessment](../results/overall_trial/ASSESSMENT.md)

## DINO transfer

The additional comparison evaluates distilled DINOv3 ViT-S/16 at 224 and 128 pixels, a random ViT-S/16 control at 224 pixels, DINOv2 ViT-S/14, and its random control. Match convolutional heads, training layouts, physical validation, and seeds. Freeze the backbones and time the entire prediction, including the encoder. The comparison includes Multiscale CNN, Window search, Hybrid + window, and Robust CNN. Use 60 layouts with 24 typical processes and 30 layouts with 16 severe processes, all distinct from the main comparison. Retain the same families and scoring rule. [DINOv3 model](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [DINOv3 paper](https://arxiv.org/abs/2508.10104) · [Experiment commands](../experiments/README.md) · [Transfer results](../results/overall_trial/dino_transfer/)
