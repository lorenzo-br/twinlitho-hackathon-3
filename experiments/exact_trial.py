"""Score the frozen exact planner on the official splits and the joint audit.

"Exact window, fast hybrid" is the primary method. The full solver and its balanced and robust
settings are declared alternatives.
The audit layouts are new, but its processes fall inside the planning range. `exact_sensitivity.py`
covers processes outside that range and other scenario grids.

The configuration was fixed on validation layouts (1000-1011, 1200-1207) before this run. The rule
was the highest (2 * nominal + stress) / 3, which mirrors the two nominal splits and the shifted one.
The first run stopped on an error in reading the metric names, before any score was shown. The
planner was not changed for the second run. The fast hybrid planner (`exact_cnn.py`) was added later,
frozen on the same validation layouts before its first scoring.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import fftconvolve

from experiments.exact_cnn import FastPlanner
from experiments.exact_dose import ExactPlanner
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.audit import audit_scenarios, psf_variant
from twinlitho_hackathon.engine import shift_numpy
from twinlitho_hackathon.reference import BOWTIES, HELD_CASES, Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import AUDIT_CASES, WindowEvaluator, iou_batch

METHODS = {"Exact window": None, "Exact window, balanced": .35, "Exact window, robust": .15}
FAST = "Exact window, fast hybrid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exact_trial"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    reference = Reference()
    planner = ExactPlanner(reference, device=args.device)
    solvers = {method: lambda t, w=weight: planner.plan([t], w) for method, weight in METHODS.items()}
    solvers[FAST] = FastPlanner(planner).plan
    for solve in solvers.values():
        solve(reference.geometry("lines", 1000))  # warm up on a validation layout
    doses, milliseconds = {}, {}
    cases = (*HELD_CASES, *BOWTIES, *AUDIT_CASES)
    for case in cases:
        target = reference.geometry(*case)
        for method, solve in solvers.items():
            start = perf_counter()
            dose = solve(target)[0].cpu().numpy().astype(float)
            milliseconds[case, method] = 1e3 * (perf_counter() - start)
            doses[case, method] = dose
        print(case, round(milliseconds[case, "Exact window"]), "ms", flush=True)

    rows, certificates = [], []
    for split, members, model in (("Held-out layouts", HELD_CASES, reference.nominal),
                                  ("Unseen bowties", BOWTIES, reference.nominal),
                                  ("Process shift", HELD_CASES, reference.shifted())):
        for case in members:
            target = reference.geometry(*case)
            for method in solvers:
                dose = doses[case, method]
                assert np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= planner.cap
                scores = reference.metrics(model.forward(dose) >= 1, target)
                rows.append(dict(split=split, family=case[0], seed=case[1], method=method,
                                 ms=milliseconds[case, method], mean_dose=dose.mean(),
                                 **scores))
    scenarios = audit_scenarios(reference.process)
    evaluator = WindowEvaluator(reference, [p for _, _, p in scenarios], args.device)
    joint = np.array([axis == "joint" for axis, _, _ in scenarios])
    _, moffat, _ = psf_variant(reference)
    p, audit = reference.process, {method: ([], [], []) for method in solvers}
    for case in AUDIT_CASES:
        target = reference.geometry(*case)
        block = np.stack([doses[case, method] for method in solvers])
        scores = evaluator.score(block, target)
        tail = iou_batch([p.gain * shift_numpy(fftconvolve(d, moffat, mode="same"), p.dx, p.dy) >= 1
                          for d in block], target)
        for i, method in enumerate(solvers):
            for store, value in zip(audit[method], (scores[i, 0], scores[i, joint], tail[i])):
                store.append(value)
    for case in cases:
        for method in ("Exact window", FAST):
            margin = planner.margin([doses[case, method]], [reference.geometry(*case)])[0]
            certificates.append(dict(method=method, family=case[0], seed=case[1], worst_margin=margin,
                                     exact=margin > 0))

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "benchmark.csv", rows)
    write_csv(args.output / "certificates.csv", certificates)
    summary = []
    for method in solvers:
        entry = dict(method=method)
        for split in dict.fromkeys(r["split"] for r in rows):
            group = [r for r in rows if (r["split"], r["method"]) == (split, method)]
            entry[split] = np.mean([r["IoU"] for r in group])
            entry[split + " missing"] = sum(not np.isfinite(r["edge_nm"]) for r in group)
        nominal, stress, tail = (np.asarray(v) for v in audit[method])
        entry.update(audit_nominal=nominal.mean(), audit_stress=stress.mean(),
                     audit_p10=np.quantile(stress, .1), audit_moffat=tail.mean(),
                     median_ms=np.median([milliseconds[c, method] for c in HELD_CASES]))
        summary.append(entry)
        print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in entry.items()})
    write_csv(args.output / "summary.csv", summary)
    for method in ("Exact window", FAST):
        group = [c for c in certificates if c["method"] == method]
        print(method, "certified exact:", sum(c["exact"] for c in group), "/", len(group))


if __name__ == "__main__":
    main()
