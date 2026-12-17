"""Check finalist dose maps through paired virtual writes and export example recipes."""

import argparse
import json
from pathlib import Path

from twinlitho_hackathon import configure_runtime

import numpy as np

from .attention_trial import slug
from .overall_protocol import SEEDS, target
from .overall_trial import build, read_lock
from twinlitho_hackathon.benchmark import ROBUST
from twinlitho_hackathon.reference import FAMILIES, Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.virtual import (
    DRIFT_PROFILES, build_arms, demonstrate, evaluate_arms, fiducial_experiment, instrument_for, settings_for,
)
from twinlitho_hackathon.window import HYBRID_WINDOW


def evaluate(reference, reference_results, out):
    winner = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    lock, cases, _ = read_lock(reference, out)
    methods = tuple(dict.fromkeys((winner["recommended"], winner["max_utility"], HYBRID_WINDOW, ROBUST)))
    layouts = tuple(case for family in (*FAMILIES, "bowtie")
                    for case in [case for case in cases[0] if case[0] == family][:3])
    v2 = reference.v2
    instrument = instrument_for(v2, "serpentine")
    rows = []
    for seed in SEEDS:
        predictors, _ = build(reference, seed, reference_results, out, lock["policy"], requested=methods)
        for family, layout in layouts:
            mask = target(reference, (family, layout))
            settings = settings_for(reference, family, layout)
            model = v2.Model(settings)
            doses = {name: predict(mask) for name, predict in predictors.items()}
            duration = max(1., *(v2.recipe(dose, settings, instrument)["estimated_us"] for dose in doses.values()))
            planned = {name: model.forward(dose) >= 1. for name, dose in doses.items()}
            for profile in DRIFT_PROFILES:
                actual, estimate, _ = fiducial_experiment(duration, seed=layout, profile=profile)
                for name, dose in doses.items():
                    pre = build_arms(v2, dose, settings, instrument, estimate)
                    outputs, _ = evaluate_arms(v2, settings, mask, dose, planned[name], pre, actual)
                    for row in outputs:
                        rows.append(dict(seed=seed, family=family, layout_seed=layout, profile=profile,
                                         method=name, common_drift_duration_us=duration, **row))
        if seed == SEEDS[0]:
            family, layout = next(case for case in layouts if case[0] == "bowtie")
            mask = target(reference, (family, layout))
            for name in tuple(dict.fromkeys((winner["recommended"], HYBRID_WINDOW))):
                demonstrate(reference, mask, predictors[name](mask), out / "recipes" / slug(name),
                            family=family, seed=layout)
        print(f"Virtual writes checked for seed {seed}", flush=True)
    summary = []
    for name in methods:
        for mode in ("direct", "compensated"):
            group = [r for r in rows if r["method"] == name and r["mode"] == mode]
            summary.append(dict(method=name, mode=mode, n=len(group), planned_IoU=np.mean([r["planned_IoU"] for r in group]),
                                delivered_IoU=np.mean([r["IoU"] for r in group]),
                                p10_delivered_IoU=np.quantile([r["IoU"] for r in group], .1),
                                mean_RMSE=np.mean([r["rmse"] for r in group]),
                                mean_time_us=np.mean([r["estimated_us"] for r in group]),
                                skipped=sum(r["skipped"] for r in group), clipped=sum(r["clipped"] for r in group)))
    write_csv(out / "virtual_pairs.csv", rows)
    write_csv(out / "virtual_summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/overall_trial"))
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    evaluate(Reference(), args.reference_results, args.output)


if __name__ == "__main__":
    main()
