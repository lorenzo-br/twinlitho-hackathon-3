"""Official shifted layouts with a measurement allowed. This is NOT the official shifted split.

The benchmark gives planners nominal inputs only. Here the planner first reads noisy binary images of
one or two virtual test exposures, then re-plans, exactly as in `worlds.py`. The hidden process is the
public shift, which lies inside the filter's prior. The second test pattern is fixed in advance. Trials differ in the resist and reading noise.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.worlds import Gaussians, World, candidates, infer, replan, test_pattern
from twinlitho_hackathon.reference import HELD_CASES, Reference
from twinlitho_hackathon.report import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/worlds/measured_shift.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)  # torch 2.4.0 CPU logit and logsumexp can return inf with more
    reference, device = Reference(), args.device
    shifted = reference.shifted()
    p = shifted.process
    masks = [reference.geometry(*c) for c in HELD_CASES]
    targets = torch.tensor(np.stack(masks), device=device, dtype=torch.float32)
    tensor = lambda a: torch.tensor(a, device=device, dtype=torch.float32)
    pattern, other, rows = test_pattern(device), candidates(device)[12], []
    for trial in range(args.trials):
        world = World("two-Gaussian", np.array([p.gain, p.core, p.halo, p.fraction]), (p.dx, p.dy),
                      (31415, trial), device)
        first = world.test_exposure(pattern)
        fit = lambda images, patterns: infer(torch.stack(images), torch.stack(patterns), True)[0]
        posterior = fit([first], [pattern])
        plans = {"1 test": replan(targets, Gaussians(tensor(posterior[0])), posterior[1])}
        posterior = fit([first, world.test_exposure(other, 2)], [pattern, other])
        plans["2 tests, fixed other"] = replan(targets, Gaussians(tensor(posterior[0])), posterior[1])
        for method, doses in plans.items():
            for case, mask, dose in zip(HELD_CASES, masks, doses.cpu().numpy().astype(float), strict=True):
                scores = reference.metrics(shifted.forward(dose) >= 1, mask)
                rows.append(dict(trial=trial, family=case[0], seed=case[1], method=method, **scores))
        print(trial, {m: round(float(np.mean([r["IoU"] for r in rows if r["method"] == m
                                              and r["trial"] == trial])), 4) for m in plans}, flush=True)
    for method in plans:
        values = np.array([r["IoU"] for r in rows if r["method"] == method]).reshape(args.trials, -1)
        print(f"{method:20s} IoU {values.mean():.4f}, trials {values.mean(1).min():.4f} to "
              f"{values.mean(1).max():.4f}, worst layout {values.min():.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
