# FineWare

**Exact dose planning for electron-beam lithography: a neural network proposes the dose, a convex solver finishes it, and a certificate shows that the simulated pattern is exact.**

Our answer to [challenge 3.21, *TwinLitho: Machine Learning for Forward, Inverse, and Digital Twin-Driven Electron-Beam Lithography in SEM and STEM*](https://github.com/KenanElibol/TwinLitho) (Kenan Elibol, MPI-FKF), Machine Learning for Microscopy Hackathon 3.

<p align="center">
  <a href="submission/FineWare_Pitch.mp4"><img src="docs/images/video.jpg" width="720" alt="Watch the 2-minute video: the problem, the method and the results"></a>
</p>

| Watch | Length | Language |
|---|---|---|
| **[Project video](submission/FineWare_Pitch.mp4)**: the problem, the method, the results and where it fails | 2 min | English, with [captions](submission/FineWare_Pitch.en.srt) |

| Read | For |
|---|---|
| **[2-page summary](submission/FineWare_Project_Summary_v4.pdf)** ([Word](submission/FineWare_Project_Summary_v4.docx)) | the essentials |
| [Technical report](docs/REPORT.md) | methods, reproduction, results, failure analysis and data use |
| [Score of every layout](results/exact_trial/benchmark.csv) | the required CSV, in the organizer's nine columns; [baselines and earlier methods](results/benchmark.csv) in the same format |
| [Executed notebook](TwinLitho_Hybrid.ipynb) ([HTML](submission/TwinLitho_Report.html)) | baselines, our earlier hybrid and the first virtual instrument study |

## Main results

**All 20 nominal layouts of the official benchmark print exactly**, in a median of 132 ms per held-out layout on one CPU thread.

![Two official layouts: the target, what a uniform dose prints, the FineWare dose and what it prints](docs/images/plans.png)

*Official layouts rings 100 and bowtie 205 at the nominal process. The uniform dose is the benchmark's. The network never saw a bowtie during training.*

**An exact pattern is not yet a robust one. Measuring the process first closes most of the gap.**

![Mean IoU under the official process shift and in 40 hidden simulated processes](docs/images/robustness.png)

*The two panels use different layouts and processes and are not comparable with each other. The calibration exposures are extra information, so the right panel is not a benchmark score.*

- **The main method loses under the shift.** It scores 0.234, below our earlier hybrid (0.276), which is also faster. The robust mode reaches 0.358 and gives up nominal accuracy (0.864 on held-out layouts).
- **Reading the drift again while writing pays.** On 36 trials with new random drifts, re-reading the fiducials and re-planning the rows not yet written raised mean IoU from 0.923 to 0.985.
- **Planning through the virtual instrument pays too.** On 36 paired virtual writes, mean delivered IoU rose from 0.856 with our earlier hybrid to 0.973.

All fabrication outcomes are simulated.

## Answers to the expected outputs

| The challenge asks for | Our answer | Evidence |
|---|---|---|
| Runnable notebook or script, with instructions | one command scores the main method, one replays the baselines | [Run it](#run-it) |
| Benchmark against uniform exposure and physics-based optimization, on the three splits | 1.000, 1.000 and 0.234, against 0.320, 0.795 and 0.082 for physics optimization | [128 rows](results/exact_trial/benchmark.csv), [certificates](results/exact_trial/certificates.csv) |
| Target, dose, developed pattern and error map | three nominal layouts, with missed and unintended exposure in separate colors | [figure](results/exact_trial/figures/examples.png) |
| Digital twin with beam coordinates, dwell times and scan sequence | TwinLitho v2.0 recipes in JSON and CSV | [recipe](results/exact_trial/v2/instrument_aware), [trials](results/exact_trial/v2/audit_pairs.csv) |
| Planned against delivered dose | the same write without drift, with drift and compensated | [figure](results/exact_trial/figures/virtual_execution.png), [metrics](results/exact_trial/v2/metrics.csv) |
| Fidelity, prediction time, robustness and a failure case | ring 103 prints nothing after the shift; the robust mode recovers part of it (IoU 0.306) | [figure](results/exact_trial/figures/failure_shift.png), [analysis](docs/REPORT.md#8-exact-dose-design-primary-method) |
| Advanced extension | feedback from test exposures, drift tracking during the write and planning through the instrument | [calibration](docs/REPORT.md#9-closed-loop-planning-in-unknown-processes), [drift](docs/REPORT.md#reading-fiducials-during-the-write) |

<details>
<summary><b>Full benchmark table</b></summary>

| Method | Held-out layouts (n=12) | Unseen bowties (n=8) | Process shift (n=12) | Missing contours under shift | CPU time (ms) |
|---|---:|---:|---:|---:|---:|
| Uniform | 0.129 | 0.652 | 0.003 | 10/12 | <0.01 |
| Physics 35 | 0.320 | 0.795 | 0.082 | 6/12 | 69.6 |
| ML (official) | 0.207 | 0.794 | 0.097 | 8/12 | 1.8 |
| ML + refine 5 | 0.240 | 0.762 | 0.069 | 8/12 | 14.3 |
| Robust CNN | 0.817 | 0.961 | 0.274 | 0/12 | 4.0 |
| Window search | 0.901 | 0.955 | 0.272 | 2/12 | 18.6 |
| Hybrid + window (earlier method) | 0.924 | 0.987 | 0.276 | 3/12 | 77.6 |
| **Exact window, fast hybrid (main method)** | **1.000** | **1.000** | 0.234 | 4/12 | 132† |
| Exact window | **1.000** | **1.000** | 0.239 | 4/12 | 3,084† |
| Exact window, balanced | 0.964 | 0.996 | 0.294 | 3/12 | 3,038† |
| Exact window, robust | 0.864 | 0.993 | **0.358** | 1/12 | 2,961† |

Values are mean intersection over union (IoU) per layout, from the primary seed (`321`). The shifted split reuses the nominal dose predictions. CPU time is the mean across held-out layouts of each layout's median over three warmed predictions, on one thread of an AMD Ryzen 7 5700X. Training and forward scoring are outside the timer. [Earlier methods](results/benchmark_summary.csv) · [Exact planners](results/exact_trial/summary.csv)

† Median over held-out layouts, one prediction each, on one thread of an Intel Core i9-13900KF with other processes active. Do not compare these times directly with the other rows. An earlier run of Hybrid + window on that processor took 47.1 ms.

</details>

## How it works

```mermaid
flowchart LR
    T["Target pattern"] --> N["Neural network<br/>proposes a dose"]
    N --> S["Convex solver<br/>40 steps"]
    S --> C{"Worst pixel<br/>margin > 0?"}
    C -- yes --> D["Certified dose"]
    C -- no --> F["More steps, then<br/>the full solver"]
    F --> D
    D --> V["Virtual instrument<br/>recipe and drift tracking"]
    M["Two noisy test exposures<br/>(optional)"] -.-> P["Inferred process"]
    P -.-> S
```

At the nominal process the exposure is linear in the dose. Asking for an exposure of at least 1 on the target and below 1 elsewhere is therefore a convex problem. If the worst pixel has a positive margin, the simulated pattern equals the target. All 52 scored layouts have that certificate.

| Mode | Use it when | Held-out | Bowties | Shift |
|---|---|---:|---:|---:|
| **fast hybrid** | the process is known or measured | 1.000 | 1.000 | 0.234 |
| balanced | some tolerance is worth a small loss | 0.964 | 0.996 | 0.294 |
| robust | the process may move and cannot be measured | 0.864 | 0.993 | 0.358 |

<details>
<summary><b>Where each part is</b></summary>

| Path | Contents |
|---|---|
| [`experiments/`](experiments/README.md) | the main method (`exact_dose.py`, `exact_cnn.py`), its scoring, calibration, drift tracking, printability limits and earlier studies |
| [`twinlitho_hackathon/`](twinlitho_hackathon/) | baselines, earlier hybrid, evaluation and virtual writing |
| [`results/`](results/RESULTS.md) | published tables, dose maps, checkpoints, figures and recipes |
| [`docs/`](docs/) | technical report, plan, validation record and model selection protocol |
| [`submission/`](submission/) | summary, video, captions and rendered notebook |
| [`challenge/`](challenge/README.md) | how to fetch the official simulator, integrity checks and its license |

</details>

## Run it

Git and Python 3.11, from the root of this repository:

```text
git clone https://github.com/KenanElibol/TwinLitho.git challenge/TwinLitho
git -C challenge/TwinLitho checkout --detach 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f
python -m twinlitho_hackathon.reference_inputs

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip check
```

| Command | Result |
|---|---|
| `python -m experiments.exact_trial --output results_replay/exact_trial` | scores the main method and its modes |
| `python reproduce.py --output results_replay --compare results` | replays the baselines and earlier methods and compares them with the published tables |
| `python -m pytest -q` | runs the 37 tests |

On 17 December 2026 we scored the main method from a fresh clone: all 128 rows were identical to the published ones, and all 52 certificates passed.

The comparison in `reproduce.py` is exact, and its published tables come from an AMD Ryzen 7 5700X. On another processor the replay can finish and then report divergent values, because a rounding difference can move a pixel across the development threshold. On an Intel Core i9-13900KF, two of 384 rows changed, by less than 0.0005 IoU, and all official means were unchanged at three decimals. [Tested versions and cross-processor comparison](docs/VALIDATION.md)

<details>
<summary><b>Other platforms and the notebook</b></summary>

The pinned CPU requirements target Windows and Linux x86-64. On other platforms, install `requirements.txt` with a compatible PyTorch build, or use `conda env create -f environment.yml` and `conda activate TwinLitho`. If PowerShell blocks activation, call `.\.venv\Scripts\python.exe` from the repository root with the same arguments. To use an existing checkout of the simulator, set `TWINLITHO_REPO`. The notebook and the replay write to `results_replay/` by default.

</details>

## Where it fails

![Ring 103 after the official process shift: the exact plan prints nothing, the robust mode recovers part of the rings](results/exact_trial/figures/failure_shift.png)

*Ring 103 after the official shift. The exact plan prints nothing (IoU 0.000); the robust mode recovers part of the rings (IoU 0.306). Blue is missing and red is extra.*

## Limits

- Everything is simulated. The certificate is a property of the official simulator, not of a physical exposure.
- The exact plan is fragile: after the official shift, 5 of 12 layouts score IoU 0.
- The planning range of the new modes contains the public shift. The planner receives nominal inputs and no measurement of it. [Selection and data use](docs/REPORT.md#selection-and-data-use)
- Calibration and drift tracking use information that the benchmark does not provide, so we report them separately. With one test exposure, mean IoU in the hidden processes is 0.817; with two, 0.950.
- Other public entries report related ideas: [threshold-aware development and a calibration exposure](https://github.com/SakibulIslamSazzad/mic3-twinlitho-dose), [a margin loss and a calibration print](https://github.com/prathampatil/twinlitho-inverse), and [a label-free CNN with a calibration mark](https://github.com/christian-querrey/twinlitho-dose-cnn).

## Team

| Name | Role |
|---|---|
| Lorenzo Leopoldino Ansolin | Multidisciplinary Developer |
| Rodrigo Ivan Goytia Mejia | Lead Multidisciplinary Developer |
| Kenny Douglas Grzesczak | Multidisciplinary Developer |

itt-Oceaneon / UNISINOS; Emergeware Technologies

## Credits

Kenan Elibol wrote the challenge simulator, the reference benchmark and the TwinLitho v2.0 engine, under the [MIT License](challenge/UPSTREAM_LICENSE.txt). They are downloaded from the official repository and are not copied here. The published PMMA/Si and HSQ/Si records keep the citations of the original dataset. Training uses layouts generated by the challenge code. [Inputs and data use](challenge/README.md)

## License

[MIT](LICENSE). The license covers the code and documents of this repository. The challenge simulator and data belong to their authors and are not included.
