"""Plan through the virtual instrument: one convex program from commanded dose to developed pattern.

For a fixed write schedule, charge deposition under the estimated drift is linear in the commanded
dose, and so are scattering and gain. The max-margin program therefore applies unchanged to the
whole chain. The schedule depends on the dwell times, so it is refreshed between solves.

Trials reuse the paired audit of `virtual.py`: the same layouts, drift profiles, fiducials and
instrument. Every plan sees the same physical drift. Planning only uses the fiducial estimate.
"""

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from experiments.exact_dose import ExactPlanner
from experiments.worlds import Gaussians
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.benchmark import HYBRID, NOMINAL, ROBUST, make_predictors, make_refiner
from twinlitho_hackathon.engine import DoseCNN, shift_numpy
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.virtual import (
    DRIFT_PROFILES, VIRTUAL_AUDIT_CASES, command_arrays, compensate, deposition, fiducial_experiment,
    instrument_for, scan_order, settings_for, virtual_delivery,
)
from twinlitho_hackathon.window import HYBRID_WINDOW, DosePortfolio

STAGES = (((20, 200, .10), (60, 300, .05), (200, 400, .02)), ((200, 300, .02),), ((200, 300, .01),))


def aware_reference(reference, core):
    aware = copy.copy(reference)
    aware.process = replace(reference.process, core=core)
    aware.nominal = reference.model(aware.process)
    return aware


def hybrid_planner(reference, results):
    """The submitted Hybrid + window method with its shipped weights and frozen policy."""
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    states = torch.load(results / "model_weights.pt", map_location="cpu", weights_only=True)
    models = {}
    for name in (NOMINAL, ROBUST):
        network = DoseCNN(reference.process.cap)
        network.load_state_dict(states[name])
        models[name] = dict(network=network.eval())
    models["Supervised CNN"] = models[NOMINAL]  # unused here, required by the shared factory
    refiner = make_refiner(reference, metadata["refinement"])
    hybrid = make_predictors(reference, models, metadata["refinement"], refiner=refiner)[HYBRID]
    portfolio = DosePortfolio(reference, models[NOMINAL]["network"], models[ROBUST]["network"],
                              hybrid, refine_from=refiner)
    return lambda target: portfolio.predict(target, HYBRID_WINDOW, metadata["policies"][HYBRID_WINDOW])


def through_instrument(v2, settings, instrument, target, start, drift):
    """Max-margin commanded dose for the delivered, scattered and quantized pattern."""
    rows, cols = scan_order(instrument.order)
    rank = np.empty((80, 80), dtype=int)
    rank[rows, cols] = np.arange(rows.size)
    factor = .01 * settings.threshold_uC_cm2 * .5**2 / instrument.current
    shortest = instrument.min / factor
    physics = Gaussians(torch.tensor([[settings.gain, settings.effective_core, settings.halo,
                                       settings.fraction]], dtype=torch.float32))
    aligned = torch.tensor(shift_numpy(target, -settings.dx, -settings.dy), dtype=torch.float32)
    model, best = v2.Model(settings), None
    current, schedule = start, v2.recipe(start, settings, instrument)
    for stages in STAGES:
        _, _, times, _ = command_arrays(schedule)
        shots = [rank[c["row"], c["col"]] for c in schedule["commands"]]
        operator = deposition(rows, cols, np.interp(np.arange(rows.size), shots, times), drift)
        operator = torch.sparse_csr_tensor(*(torch.as_tensor(a) for a in (
            operator.indptr, operator.indices, operator.data.astype(np.float32))), size=operator.shape)
        fraction = np.clip(current[rows, cols] / 4., 1e-4, .995)
        z = torch.logit(torch.tensor(fraction, dtype=torch.float32)).requires_grad_(True)
        for sharpness, steps, rate in stages:
            optimizer = torch.optim.Adam([z], lr=rate)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                landed = (operator @ (4 * z.sigmoid())[:, None]).view(1, 80, 80)
                slack = (2 * aligned - 1) * (physics(landed)[0, 0] - 1)
                (torch.logsumexp(-sharpness * slack.flatten(), 0) / sharpness).backward()
                optimizer.step()
        current = np.zeros((80, 80))
        current[rows, cols] = (4 * z.sigmoid()).detach().double().numpy()
        # Doses that cannot reach the shortest dwell are dropped rather than rounded by the engine.
        current[current < shortest] = 0.
        schedule = v2.recipe(current, settings, instrument)
        exposure = model.forward(virtual_delivery(schedule, drift)[0])
        margin = ((2 * target - 1) * (exposure - 1)).min()
        if best is None or margin > best[0]:
            best = margin, schedule
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation", action="store_true", help="Use validation layouts instead.")
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    reference = Reference()
    v2, inst = reference.v2, instrument_for(reference.v2, "serpentine")
    cases = [(f, s) for f in ("lines", "dots", "rings") for s in (1000, 1001)] if args.validation \
        else VIRTUAL_AUDIT_CASES
    aware = aware_reference(reference, settings_for(reference, *cases[0]).effective_core)
    planners = {
        "Hybrid + window": hybrid_planner(reference, args.results),
        "Hybrid + window, effective core": hybrid_planner(aware, args.results),
        "Exact window, effective core":
            lambda t, p=ExactPlanner(aware): p.plan([t])[0].numpy().astype(float),
    }
    rows = []
    for family, seed in cases:
        target, settings = reference.geometry(family, seed), settings_for(reference, family, seed)
        model = v2.Model(settings)
        plans = {name: np.asarray(plan(target), dtype=float) for name, plan in planners.items()}
        # The committed audit's drift time scale, shared by every plan.
        duration = max(v2.recipe(plans["Hybrid + window"], settings, inst)["estimated_us"], 1.)
        for profile in DRIFT_PROFILES:
            actual, estimated, _ = fiducial_experiment(duration, seed=seed, profile=profile)
            recipes = {f"{name}, compensated": compensate(v2, plan, settings, inst, estimated)[1]
                       for name, plan in plans.items()}
            recipes["Exact through the instrument"] = through_instrument(
                v2, settings, inst, target, plans["Exact window, effective core"], estimated)
            for name, recipe in recipes.items():
                delivered, _ = virtual_delivery(recipe, actual)
                iou = v2.score(model.forward(delivered) >= 1., target, delivered)[0]
                rows.append(dict(family=family, seed=seed, drift=profile, method=name, IoU=iou,
                                 estimated_us=recipe["estimated_us"], shots=len(recipe["commands"]),
                                 mean_dose=float(delivered.mean())))
            print(family, seed, profile, {r["method"]: round(r["IoU"], 4) for r in rows[-len(recipes):]},
                  flush=True)
    for name in recipes:
        group = [r for r in rows if r["method"] == name]
        iou = np.array([r["IoU"] for r in group])
        print(f"{name:46s} IoU {iou.mean():.4f} min {iou.min():.4f} exact {(iou == 1).sum()}/{len(iou)} "
              f"write {np.mean([r['estimated_us'] for r in group]):.0f} us")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)


if __name__ == "__main__":
    main()
