# Official TwinLitho inputs

FineWare uses the organizer's [TwinLitho repository at commit `4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f`](https://github.com/KenanElibol/TwinLitho/tree/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f). From the FineWare root, fetch the checkout and run the integrity check:

```text
git clone https://github.com/KenanElibol/TwinLitho.git challenge/TwinLitho
git -C challenge/TwinLitho checkout --detach 4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f
python -m twinlitho_hackathon.reference_inputs
```

For an existing official checkout, set `TWINLITHO_REPO` to its path and run the last command. The verifier also accepts a path as a positional argument. It uses the Python standard library and accepts equivalent LF and CRLF checkout line endings. FineWare verifies all four files and consumes their verified contents on each run, before executing upstream code. The v2.0 engine and resist records are also checked against the versions embedded in the notebook.

| Official input | Use in FineWare | SHA-256 after CRLF normalization |
| --- | --- | --- |
| `TwinLitho_Challenge.ipynb` | Simulator, layout generator, metrics, official learned baseline and calibration exercises | `9c359c72b5446dc8cee7c1c46923bc45e9f4320c8c6aec9b5ee2df423d9e3945` |
| `twinlitho_workflows.py` | TwinLitho v2.0 JSON exchange, recipe generation and virtual writing engine | `84731bb3275bc873b1ad1a1b632021f6e8075dee965b093c9bd0061bf75b3a3c` |
| `twinlitho_resists/parameters.csv` | Nineteen published PMMA/Si and HSQ/Si calibration records, with source locators | `ea9b1c6035f1a31a1845cde7bc13d5fe5fe4c07509c45b9bf5a780df6ba0ea91` |
| `reference-results/benchmark.csv` | 128 per-layout scores for the four official baseline methods | `8c8dbba3e900cddc7746f4273b1407b04f4f60a56b8eaf0de058983a697cf23d` |

The challenge supplies a deterministic layout generator. FineWare uses it to generate 288 training masks for the primary model and evaluates on the organizer's held-out, bowtie and process-shift splits. Additional FineWare audits use separate layouts and simulated scenarios. The experimental resist records are used for the original calibration exercises. [Technical plan](../docs/PLAN.md) · [Official data notes](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/EXPERIMENTAL_DATA.md)

The downloaded TwinLitho checkout is ignored by Git. The `results/` directory contains FineWare's generated outputs, including a submission CSV with the same schema as the upstream reference and additional participant methods. [Submission instructions](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/SUBMISSION.md) · [Upstream MIT notice](UPSTREAM_LICENSE.txt)
