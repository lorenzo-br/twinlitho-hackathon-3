# FineWare

FineWare predicts spatial electron-beam dose maps and converts them into virtual exposure recipes for **Microscopy Hackathon 3, Challenge 3.21 (TwinLitho)**. It combines a physics-informed neural predictor, dose optimization over a process window, and drift compensation for simulated SEM and STEM writing.

**Lorenzo Leopoldino Ansolin, Rodrigo Ivan Goytia Mejia, and Kenny Douglas Gretzkie**

## Submission

| Deliverable | Location |
| --- | --- |
| Two-page project summary | [FineWare Project Summary (PDF)](submission/FineWare_Project_Summary.pdf) |
| Two-minute pitch | [Video](submission/FineWare_Pitch.mp4) and [English captions](submission/FineWare_Pitch.en.srt) |
| Runnable analysis | [Executed Jupyter notebook](TwinLitho_Hybrid.ipynb) and [rendered HTML](submission/TwinLitho_Report.html) |
| Submission report | [Methods, results, failure analysis, and data use](docs/REPORT.md) |
| Required per-layout CSV | [Official-split benchmark](results/benchmark.csv), 384 rows in the organizer's nine-column format |
| v2.0 digital twin | [Reimported forward simulation](results/v2/forward.json), [compensated serpentine recipe (JSON)](results/v2/serpentine_compensated.json), [recipe (CSV)](results/v2/serpentine_compensated.csv), and [execution metrics](results/virtual_summary.csv) |

## Official benchmark

| Method | Held-out layouts (n=12) | Unseen bowties (n=8) | Process shift (n=12) | Missing contours under shift | CPU time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 0.129 | 0.652 | 0.003 | 10/12 | <0.01 |
| Physics 35 | 0.320 | 0.795 | 0.082 | 6/12 | 69.6 |
| ML (official) | 0.207 | 0.794 | 0.097 | 8/12 | 1.8 |
| ML + refine 5 | 0.240 | 0.762 | 0.069 | 8/12 | 14.3 |
| Robust CNN | 0.817 | 0.961 | 0.274 | 0/12 | 4.0 |
| Window search | 0.901 | 0.955 | 0.272 | 2/12 | 18.6 |
| **Hybrid + window** | **0.924** | **0.987** | **0.276** | 3/12 | 77.6 |

Values are mean per-layout intersection over union (IoU) from the primary seed (`321`). The shifted split reuses the nominal dose predictions. CPU time is the mean across held-out layouts of each layout's median over three warmed predictions, measured on one thread of an AMD Ryzen 7 5700X. Training and forward scoring are outside the timer. [Complete results](results/benchmark_summary.csv)

FineWare submits `Hybrid + window` for the primary inverse-dose task. In the independent perturbation audit, `Robust CNN` achieved a 10th-percentile IoU of 0.227 versus 0.123 for the hybrid. For a virtual bowtie write, compensation increased delivered IoU from 0.821 to 0.956. All fabrication outcomes are simulated. [Robustness audit](results/robustness_summary.csv) · [Virtual execution](results/virtual_summary.csv)

For the ring that develops nothing under the official shift, a follow-up trial found no single-map fix within a 0.12 nominal-IoU budget. Re-planning for the measured process removed all missing contours, which motivates pre-write calibration. [Stress-coverage trial](results/margin_trial/ASSESSMENT.md)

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
```

The pinned CPU requirements target Windows and Linux x86-64. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` from the repository root with the same arguments. On other platforms, install `requirements.txt` with a compatible PyTorch build, or use `conda env create -f environment.yml` and `conda activate TwinLitho`. Run the notebook with the configured Python kernel for interactive use. The notebook and command-line replay write to `results_replay/` by default. [Tested versions and cross-build comparison](docs/VALIDATION.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [challenge/](challenge/README.md) | Official checkout instructions, integrity checks, and upstream license. An existing checkout can be selected with `TWINLITHO_REPO`. |
| [twinlitho_hackathon/](twinlitho_hackathon/) | FineWare implementation for inverse planning, evaluation, and virtual writing. |
| [results/](results/RESULTS.md) | Committed FineWare outputs, including benchmark tables, masks and dose maps, checkpoints, figures, and recipes. |
| [docs/](docs/) | Technical plan, submission report, validation record, and supplementary model selection protocol. |
| [experiments/](experiments/README.md) | Seed sensitivity, model ablations, expanded confirmation, frozen DINO transfer, adaptive virtual writing, and stress-coverage interventions. |
| [submission/](submission/) | Summary PDF, the updated Word summary, video, English captions, and the rendered notebook. |

Kenan Elibol authored the challenge simulator, reference benchmark, and TwinLitho v2.0 engine. The official PMMA/Si and HSQ/Si records retain the citations in the upstream dataset. FineWare training uses procedurally generated layouts from the pinned challenge generator. [Challenge inputs and data use](challenge/README.md)
