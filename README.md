# FineWare

FineWare predicts spatial electron-beam dose maps and converts them into virtual exposure recipes for **Microscopy Hackathon 3, Challenge 3.21 (TwinLitho)**. A neural network proposes a dose, a convex solver finishes it through the physics model, and a certificate proves that the simulated nominal pattern is exact. Drift compensation then prepares the dose for simulated SEM and STEM writing.

**Lorenzo Leopoldino Ansolin, Rodrigo Ivan Goytia Mejia, and Kenny Douglas Gretzkie**

## Submission

| Deliverable | Location |
| --- | --- |
| Two-page project summary | [FineWare Project Summary (Word)](submission/FineWare_Project_Summary_v3.docx) |
| Two-minute pitch | [Video](submission/FineWare_Pitch.mp4) and [English captions](submission/FineWare_Pitch.en.srt) |
| Runnable analysis | [Executed Jupyter notebook](TwinLitho_Hybrid.ipynb) and [rendered HTML](submission/TwinLitho_Report.html) |
| Submission report | [Methods, results, failure analysis, and data use](docs/REPORT.md) |
| Required per-layout CSV | [Primary method and its settings](results/exact_trial/benchmark.csv), 128 rows, and [baselines and earlier methods](results/benchmark.csv), 384 rows, both in the organizer's nine-column format |
| v2.0 digital twin | [Exact plans in the virtual instrument](results/exact_trial/v2/audit_pairs.csv). Earlier Hybrid + window demonstration: [Reimported forward simulation](results/v2/forward.json), [compensated serpentine recipe (JSON)](results/v2/serpentine_compensated.json), [recipe (CSV)](results/v2/serpentine_compensated.csv), and [execution metrics](results/virtual_summary.csv) |

## Official benchmark

| Method | Held-out layouts (n=12) | Unseen bowties (n=8) | Process shift (n=12) | Missing contours under shift | CPU time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.129 | 0.652 | 0.003 | 10/12 | <0.01 |
| Physics 35 | 0.320 | 0.795 | 0.082 | 6/12 | 69.6 |
| ML (official) | 0.207 | 0.794 | 0.097 | 8/12 | 1.8 |
| ML + refine 5 | 0.240 | 0.762 | 0.069 | 8/12 | 14.3 |
| Robust CNN | 0.817 | 0.961 | 0.274 | 0/12 | 4.0 |
| Window search | 0.901 | 0.955 | 0.272 | 2/12 | 18.6 |
| Hybrid + window (earlier method) | 0.924 | 0.987 | 0.276 | 3/12 | 77.6 |
| **Exact window, fast hybrid** | **1.000** | **1.000** | 0.234 | 4/12 | 132† |
| Exact window | **1.000** | **1.000** | 0.239 | 4/12 | 3,084† |
| Exact window, balanced | 0.964 | 0.996 | 0.294 | 3/12 | 3,038† |
| Exact window, robust | 0.864 | 0.993 | **0.358** | 1/12 | 2,961† |

Values are mean per-layout intersection over union (IoU) from the primary seed (`321`). The shifted split reuses the nominal dose predictions. CPU time is the mean across held-out layouts of each layout's median over three warmed predictions, measured on one thread of an AMD Ryzen 7 5700X. Training and forward scoring are outside the timer. [Earlier methods](results/benchmark_summary.csv) · [Exact planners](results/exact_trial/summary.csv)

† Median over held-out layouts, one prediction each, on one thread of an Intel Core i9-13900KF with other processes active. Do not compare these times directly with the other rows. An earlier run of Hybrid + window on that processor took 47.1 ms.

FineWare submits `Exact window, fast hybrid` for the primary inverse-dose task. At the nominal process, exposure is linear in the dose, so requiring exposure of at least 1 on the target and below 1 elsewhere is a convex problem. A positive worst-pixel margin proves nominal IoU 1 in the official simulator. Both exact planners have that certificate on all 52 scored layouts. [Method](docs/REPORT.md#8-exact-dose-design-primary-method) · [Certificates](results/exact_trial/certificates.csv)

**An exact nominal pattern is not a robust one.** Under the official shift, the exact planners score IoU 0 on 5 of 12 layouts and fall below Hybrid + window, which is also faster. The balanced setting exceeds Hybrid + window on all three splits, and the robust setting has the best shifted score. The planning range of all new settings contains the public shift. All fabrication outcomes are simulated.

In 36 paired virtual writes, planning through the instrument raised mean delivered IoU from 0.856 with Hybrid + window to 0.973. In a separate drift study, reading the fiducials again during the write raised mean IoU from 0.923 to 0.985 on 36 trials with new random drifts, and from 0.969 to 0.997 on the original drift profiles. Those reads are extra information. [Paired trials](results/exact_trial/v2/audit_pairs.csv) · [Drift tracking](docs/REPORT.md#reading-fiducials-during-the-write)

### Calibration before writing

Outside the benchmark rules, the planner can first read noisy images of virtual test exposures. On the official shifted layouts, one test gave a mean IoU of 0.907 and two gave 0.973. In 40 simulated processes hidden from the planner, two different test patterns gave 0.950, against 0.817 with one test and 0.170 without a measurement. These are not official shifted scores. [Protocol, controls, and limits](docs/REPORT.md#9-closed-loop-planning-in-unknown-processes)

For the ring that develops nothing under the official shift, an earlier trial with Hybrid + window found no single-map fix within a 0.12 nominal-IoU budget. Re-planning for the measured process removed all missing contours, which motivates pre-write calibration. [Stress-coverage trial](results/margin_trial/ASSESSMENT.md)

Other teams' public entries report related ideas: [threshold-aware soft development and a calibration exposure](https://github.com/SakibulIslamSazzad/mic3-twinlitho-dose), [a margin loss and a calibration print](https://github.com/prathampatil/twinlitho-inverse), and [a label-free CNN with a calibration mark](https://github.com/christian-querrey/twinlitho-dose-cnn).

The pitch video and project summary present the earlier Hybrid + window method. The video's timings come from an earlier run on the Intel processor (2.2 ms for Robust CNN and 47.1 ms for Hybrid + window).

## Reproduce from a fresh checkout

Run these commands from the FineWare repository root with Git and Python 3.11. Use the Windows or POSIX virtual-environment activation command for your shell.

```text
git clone https://github.com/KenanElibol/TwinLitho.git challenge/TwinLitho
git -C challenge/TwinLitho checkout --detach 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f
python -m twinlitho_hackathon.reference_inputs

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip check
python -m pytest -q
python reproduce.py --output results_replay --compare results
python -m experiments.exact_trial --output results_replay/exact_trial
```

`reproduce.py` replays the baselines and earlier methods. `exact_trial` scores the primary method and its settings.

The comparison is exact, and the published tables come from an AMD Ryzen 7 5700X. On another processor the replay can finish and then report divergent values, because a rounding difference can move a pixel across the development threshold. On an Intel Core i9-13900KF, two of 384 benchmark rows changed, by less than 0.0005 IoU, and all official means were unchanged at three decimals. [Cross-processor comparison](docs/VALIDATION.md)

The pinned CPU requirements target Windows and Linux x86-64. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` from the repository root with the same arguments. On other platforms, install `requirements.txt` with a compatible PyTorch build, or use `conda env create -f environment.yml` and `conda activate TwinLitho`. Run the notebook with the configured Python kernel for interactive use. The notebook and command-line replay write to `results_replay/` by default. [Tested versions and cross-build comparison](docs/VALIDATION.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [challenge/](challenge/README.md) | Official checkout instructions, integrity checks, and upstream license. An existing checkout can be selected with `TWINLITHO_REPO`. |
| [twinlitho_hackathon/](twinlitho_hackathon/) | FineWare implementation for inverse planning, evaluation, and virtual writing. |
| [results/](results/RESULTS.md) | Committed FineWare outputs, including benchmark tables, masks and dose maps, checkpoints, figures, and recipes. |
| [docs/](docs/) | Technical plan, submission report, validation record, and supplementary model selection protocol. |
| [experiments/](experiments/README.md) | Exact planners, closed-loop calibration, printability limits, seed sensitivity, model ablations, expanded confirmation, frozen DINO transfer, adaptive virtual writing, and stress-coverage interventions. |
| [submission/](submission/) | Project summary (Word), video, English captions, and the rendered notebook. |

Kenan Elibol authored the challenge simulator, reference benchmark, and TwinLitho v2.0 engine. The official PMMA/Si and HSQ/Si records retain the citations in the upstream dataset. FineWare training uses procedurally generated layouts from the pinned challenge generator. [Challenge inputs and data use](challenge/README.md)
