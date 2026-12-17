"""How much of the official-shift loss a measured-process re-plan recovers.

Not a benchmark entry: the official benchmark requires nominal planner inputs, and this analysis
uses the shifted process (exactly, or with measurement errors). It asks what pre-write
characterization (beam current for gain, fiducials for drift, a test exposure for the scattering
core) would be worth if the Hybrid + window map were re-planned for the measured process.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from experiments.margin_trial import load_portfolio
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.engine import FFTExposure, loss_geometry, refine, shift_numpy
from twinlitho_hackathon.reference import HELD_CASES, Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import HYBRID_WINDOW

REFINE_STEPS = 20


def compensate(dose, nominal, measured, cap):
    """Pre-shift by the measured drift change and rescale by the measured relative gain."""
    moved = shift_numpy(dose, nominal.dx - measured.dx, nominal.dy - measured.dy)
    return np.clip(moved * nominal.gain / measured.gain, 0., cap)


def replan(reference, dose, target, measured, steps=REFINE_STEPS):
    initial = compensate(dose, reference.process, measured, reference.process.cap)
    weights, offsets = loss_geometry([target])
    arrays = [torch.as_tensor(a, dtype=torch.float32) for a in (initial[None], target[None], weights, offsets)]
    return refine(FFTExposure(reference, (measured,)), arrays[0], *arrays[1:], steps, 0.)[0].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.results / "margin_trial"
    output.mkdir(parents=True, exist_ok=True)
    configure_runtime(preferred_threads=1)
    metadata = json.loads((args.results / "run_metadata.json").read_text(encoding="utf-8"))
    policy = {k: metadata["policies"][HYBRID_WINDOW][k] for k in ("nominal_weight", "nominal_tolerance")}
    reference = Reference()
    plan, _ = load_portfolio(reference, metadata, args.results / "model_weights.pt")
    p, shifted = reference.process, reference.shifted()
    q = shifted.process
    doses = {case: plan.predict(reference.geometry(*case), HYBRID_WINDOW, policy) for case in HELD_CASES}

    def gain_only(dose, _target):
        return np.clip(dose * p.gain / q.gain, 0., p.cap)

    def gain_and_drift(dose, _target):
        return compensate(dose, p, q, p.cap)

    def measured(process):
        return lambda dose, target: replan(reference, dose, target, process)

    variants = (
        ("Submitted Hybrid + window", lambda dose, _target: dose),
        ("Gain rescaled", gain_only),
        ("Gain rescaled, drift compensated", gain_and_drift),
        ("Re-planned, exact process", measured(q)),
        ("Re-planned, gain +3% and core -10%", measured(replace(q, gain=q.gain * 1.03, core=q.core * .90))),
        ("Re-planned, gain -3% and core +10%", measured(replace(q, gain=q.gain * .97, core=q.core * 1.10))),
        ("Re-planned, drift off by 1 px", measured(replace(q, dx=q.dx - 1))),
        ("Re-planned, core not measured", measured(replace(q, core=p.core))),
        ("Re-planned, all three errors", measured(replace(q, gain=q.gain * 1.03, core=q.core * .90, dx=q.dx - 1))),
    )
    rows, summary = [], []
    for label, transform in variants:
        ious, missing = [], 0
        for case in HELD_CASES:
            target = reference.geometry(*case)
            truth = target.astype(bool)
            metrics = reference.metrics(shifted.forward(transform(doses[case], target)) >= 1, truth)
            ious.append(metrics["IoU"])
            missing += not np.isfinite(metrics["edge_nm"])
            rows.append(dict(variant=label, family=case[0], seed=case[1], **metrics))
        summary.append(dict(variant=label, shift_IoU=float(np.mean(ious)), missing_contour=missing,
                            rings_103_IoU=ious[HELD_CASES.index(("rings", 103))]))
        print(f"{label:38s} IoU {np.mean(ious):.3f}  missing {missing}/12", flush=True)
    write_csv(output / "recalibration_per_layout.csv", rows)
    write_csv(output / "recalibration_summary.csv", summary)


if __name__ == "__main__":
    main()
