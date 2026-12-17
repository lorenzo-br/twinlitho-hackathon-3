"""Train with seed 821 and reuse the policies frozen by the primary run."""

import argparse
import json
from pathlib import Path

from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.audit import audit_summary, run_audit
from twinlitho_hackathon.benchmark import (
    HYBRID, NOMINAL, ROBUST, make_predictors, make_refiner, run_benchmark, summarize,
)
from twinlitho_hackathon.engine import fit_models
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import DosePortfolio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--checkpoint", type=Path, help="Save model weights for the frozen selector trial.")
    args = parser.parse_args()
    output = args.results
    primary = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    seed = 821
    configure_runtime(preferred_threads=primary["threads"])
    reference = Reference()
    models, _, _ = fit_models(reference, epochs=primary["epochs"], seed=seed)
    if args.checkpoint is not None:
        import torch

        torch.save({name: entry["network"].state_dict() for name, entry in models.items()},
                   args.checkpoint)
    refiner = make_refiner(reference, primary["refinement"])
    predictors = make_predictors(reference, models, primary["refinement"], refiner=refiner)
    portfolio = DosePortfolio(
        reference, models[NOMINAL]["network"], models[ROBUST]["network"],
        predictors[HYBRID], refine_from=refiner,
    )
    predictors.update({
        method: lambda target, m=method, p=policy: portfolio.predict(target, m, p)
        for method, policy in primary["policies"].items()
    })
    rows, _ = run_benchmark(reference, predictors, repeats=1)
    fields = ("split", "method", "n", "IoU", "Dice", "edge_nm", "missing_contour", "mean_dose")
    metrics = [dict(seed=seed, **{k: row[k] for k in fields}) for row in summarize(rows)]
    write_csv(output / "seed_sensitivity.csv", metrics)
    write_csv(output / "seed_audit.csv", [
        dict(seed=seed, **row) for row in audit_summary(run_audit(reference, predictors))
    ])


if __name__ == "__main__":
    main()
