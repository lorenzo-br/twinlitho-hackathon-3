"""Does the shifted-process score depend on how the planning scenarios happen to fall?

The default scenario grid (prior seed 1, 5 gains) has a node very close to the public shift. This
post hoc check re-plans the official layouts with other seeds and gain grids, then compares all
planners on fresh layouts under processes drawn outside the planning range.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.exact_dose import ExactPlanner, Prior
from experiments.exact_trial import METHODS
from experiments.exact_twin import hybrid_planner
from twinlitho_hackathon.reference import HELD_CASES, Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import WindowEvaluator, iou_batch

GRIDS = [Prior(), *(Prior(seed=s) for s in range(2, 10)), *(Prior(gains=g) for g in (3, 4, 6, 8))]
FRESH = [(f, s) for f in ("lines", "dots", "rings", "bowtie") for s in range(1700, 1708)]


def outside_range(p, count=48, seed=4242):
    """Processes with gain, core or drift beyond the planning range, the rest anywhere near it."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < count:
        gain, core = rng.uniform(.76, 1.22), rng.uniform(.80, 1.48)
        dx, dy = rng.integers(-3, 4, 2)
        beyond = (not .84 <= gain <= 1.13, not .90 <= core <= 1.32, max(abs(dx), abs(dy)) > 2)
        if any(beyond):
            out.append(replace(p, gain=p.gain * gain, core=p.core * core, dx=p.dx + int(dx),
                               dy=p.dy + int(dy), halo=p.halo * rng.uniform(.85, 1.2)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/exact_trial"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)  # torch 2.4.0 CPU logit and logsumexp can return inf with more
    reference = Reference()
    shifted, held = reference.shifted(), [reference.geometry(*c) for c in HELD_CASES]
    plan = lambda prior, targets, weight: ExactPlanner(reference, prior, args.device).plan(
        targets, weight).cpu().numpy().astype(float)
    rows = []
    for prior in GRIDS:
        for method, weight in METHODS.items():
            doses = plan(prior, held, weight)
            score = lambda model: float(np.mean([iou_batch(model.forward(d) >= 1, t)
                                                 for d, t in zip(doses, held, strict=True)]))
            rows.append(dict(prior_seed=prior.seed, gain_bins=prior.gains, method=method,
                             held_out=score(reference.nominal), public_shift=score(shifted)))
    for method in METHODS:
        v = np.array([r["public_shift"] for r in rows if r["method"] == method])
        print(f"{method:24s} public shift: default grid {v[0]:.4f} | 12 other grids mean {v[1:].mean():.4f} "
              f"range {v[1:].min():.4f} to {v[1:].max():.4f}", flush=True)
    write_csv(args.output / "grid_sensitivity.csv", rows)

    fresh = [reference.geometry(*c) for c in FRESH]
    hybrid = hybrid_planner(reference, args.results)
    doses = {"Hybrid + window": np.stack([hybrid(t) for t in fresh])}
    doses |= {method: plan(Prior(), fresh, weight) for method, weight in METHODS.items()}
    processes = outside_range(reference.process)
    evaluator = WindowEvaluator(reference, (reference.process, *processes))
    names = list(doses)
    table = np.stack([evaluator.score(np.stack([doses[n][i] for n in names]), t)
                      for i, t in enumerate(fresh)])  # layout, method, process
    out = []
    for j, name in enumerate(names):
        stress = table[:, j, 1:]
        out.append(dict(method=name, nominal=table[:, j, 0].mean(), outside_mean=stress.mean(),
                        outside_p10=np.quantile(stress, .1), outside_zero=(stress == 0).mean()))
        print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in out[-1].items()})
    write_csv(args.output / "outside_range.csv", out)
    rng = np.random.default_rng(0)
    for j, name in enumerate(names[1:], 1):
        gap = table[:, j, 1:] - table[:, 0, 1:]
        draws = [gap[rng.integers(0, len(gap), len(gap))][:, rng.integers(0, gap.shape[1], gap.shape[1])].mean()
                 for _ in range(4000)]
        print(f"{name} minus Hybrid + window: {gap.mean():+.4f}, 95% interval",
              np.quantile(draws, [.025, .975]).round(4))


if __name__ == "__main__":
    main()
