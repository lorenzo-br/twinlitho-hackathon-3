# FineWare validation record

## Official inputs

The challenge clone was fetched independently from Kenan Elibol's repository and checked out at `4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f`. Its four consumed files matched the existing official checkout after CRLF normalization. The notebook, v2.0 engine, resist table, and baseline CSV passed the pinned SHA-256 checks. The verifier rejects changes to any of these inputs before loading upstream code. The calibration step also verifies that the embedded data and the published resist table agree. [Input manifest and commands](../challenge/README.md)

The official splits use their original families, seeds, and scoring processes. The process-shift split evaluates the same dose predictions as the nominal held-out split. In the primary protocol, all 432 generated masks across the training, two validation, nominal test, fresh confirmation, and robustness sets were distinct by mask content. [Technical plan](PLAN.md) · [Run metadata](../results/run_metadata.json)

## Independent replay

Two headless runs retrained all three CNNs from scratch with seed 321 and executed the benchmark, robustness audit, and digital-twin workflow. The environment used Python 3.11.18, PyTorch 2.4.0+cpu, NumPy 1.26.4, SciPy 1.11.4, and Matplotlib 3.8.0 on Windows x64 with one thread on an AMD Ryzen 7 5700X. The first replay supplies the committed primary results. [CPU requirements](../requirements-cpu.txt) · [Run metadata](../results/run_metadata.json)

| Verification | Outcome |
| --- | --- |
| Automated tests | 37 FineWare tests passed on the Intel system described below, including 10 for the exact planner and its experiments. The 6 official TwinLitho tests passed in the original replay. |
| Scientific replay | Exact match across 13,216 scientific CSV rows, 264 map stacks, 3 model weight sets, the failure case and policy and fiducial diagnostics, and all 11 v2.0 files. Latencies are measured separately. |
| Official CSV | 384 rows, the original three splits, and the organizer's exact nine-column schema. |
| Official baseline parity | All 128 rows agreed in IoU, Dice, and contour distance. Maximum mean dose deviation was approximately `1.94e-15`. |
| Forward audit | float64 error below `1e-12`, float32 error below `8e-6`, adjoint error below `1e-12`, and directional gradient error below `1e-7`. |
| Virtual recipe exchange | Inverse JSON reimports for forward simulation. Tests verify JSON/CSV command parity, quantized dwell limits, blanked travel, and boundary charge accounting. |

```text
python -m pytest -q
python reproduce.py --output results_replay --compare results
```

To export a local HTML reading copy with figure descriptions, run `python -m nbconvert --to html --template classic results_replay/TwinLitho_executed.ipynb`.

The comparison checks structure, scientific values, source hashes, and input hashes. Exact mode checks the numerical-library versions and the Python major and minor version. `--atol` also checks scientific JSON values and recipe CSV contents while permitting different library builds. A run on another CPU can differ when a predicted exposure crosses the hard development threshold. In that case, compare the scientific values and discrete mask changes before interpreting cross-platform differences.

The previous Intel Core i9-13900KF run, including the pitch's timings for Uniform, Physics 35, and Hybrid + window, is recorded in commit `1765d872d886220272f7fe4ea862f6c82b862f06`. The largest observed change in official per-layout IoU between that run and the new AMD replay was approximately `0.000442`. The three official hybrid means retained their published three-decimal values. The seed 821 sensitivity results and the supplementary experiment tables retain their original measurements. Release checks regenerated DINOv2 and DINOv3 feature caches, scored the two-seed DINO transfer with the frozen heads, and reproduced the expanded comparison's decision from stored confirmation arrays. [Experiment records](../experiments/README.md)

## Exact planners

The official splits and the 32 audit layouts were scored with the pinned CPU environment on one thread of an Intel Core i9-13900KF. Other processes were active, so the times are indicative. The first scoring run stopped on an error in reading the metric names, before any score was shown, and the planner was unchanged for the second run. The fast hybrid was added later, after its configuration was frozen. The run that added it reproduced the IoU of all 96 earlier rows exactly. The margin was positive for both exact planners on all 52 scored layouts. [Scores](../results/exact_trial/benchmark.csv) · [Certificates](../results/exact_trial/certificates.csv)

An internal code review checked the convolution, drift signs, and certificate against the official simulator. It also noted that one planning scenario falls very close to the public shift and that the joint audit lies inside the planning range. The sensitivity and outside-range checks were added in response. [Report](REPORT.md#sensitivity-and-processes-outside-the-planning-range)

**Use one CPU thread for the exact planner.** On the Intel system, `torch.logit` and `torch.logsumexp` in PyTorch 2.4.0+cpu returned infinite or undefined values with four threads. One thread gave correct results, and PyTorch 2.9.1 on the same computer did not show the problem. The cause is not established and other computers were not tested. The experiment scripts set one thread.

**Environments of the new experiments.** The official scoring, the virtual instrument, and drift tracking used the pinned CPU environment. The restarts, sensitivity checks, printability map, simulated worlds, and measured shift ran on an RTX 4090 with Python 3.14.10 and PyTorch 2.9.1, so a CPU replay can differ slightly.

## Findings and limits

On seed 821, the original frozen policy reached IoU 0.934 on held-out layouts, 0.987 on bowties, and 0.268 under the official shift. The independent stress audit retains the Robust CNN's advantage in the lower tail. The selector trial missed its prespecified adoption gates on both seeds. The later stress-coverage trial also missed its gates on both seeds and left the official splits unchanged. Its code sits outside `twinlitho_hackathon/`, so the published source hashes still match. [Second seed](../results/seed_sensitivity.csv) · [Stress audit](../results/seed_audit.csv) · [Selector trial](../results/selector_trial.json) · [Stress-coverage trial](../results/margin_trial/ASSESSMENT.md)

For ring 103, combined gain loss and scattering broadening kept peak exposure below the development threshold, yielding an empty pattern. In the v2.0 demonstration, compensation improved IoU from 0.821 to 0.956 on bowtie 205 and improved all 36 paired virtual trials. The simulator assumes fixed per-shot settling and omits physical deflector travel time. The published HSQ calibration fit hits its width bound and fails to predict the measured dot. [Failure diagnosis](../results/failure_case.json) · [Virtual runs](../results/virtual_audit_summary.csv) · [Submission report](REPORT.md)
