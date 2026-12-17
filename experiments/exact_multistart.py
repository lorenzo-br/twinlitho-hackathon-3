"""Check the exact planner for local optima with diverse starts, on validation layouts only.

Also reports the best free binary mask found when the exposure physics is ignored. It is a
reference for how much any single open-loop pattern could gain, not a proven bound.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.exact_dose import ExactPlanner
from twinlitho_hackathon.reference import Reference, VALID_CASES
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import WINDOW_VALIDATION_CASES


def starts(planner, targets, aligned, prior, seed=5):
    rng = torch.Generator(aligned.device).manual_seed(seed)
    noise = lambda size: torch.rand((len(targets), 1, size, size), generator=rng, device=aligned.device)
    margin = planner.max_margin(targets)
    yield "max margin", margin
    yield "analytic prior", planner.cap * prior.sigmoid()
    yield "inverted target", 2 * (1 - aligned)
    for level in (.05, 1., 3.):
        yield f"flat {level}", torch.full_like(margin, level)
    for level in (1.5, 3.5):
        yield f"target x {level}", level * aligned
    for i in range(4):
        yield f"pixel noise {i}", planner.cap * noise(80)[:, 0]
        coarse = torch.nn.functional.interpolate(noise(10), size=80, mode="bicubic")[:, 0]
        yield f"smooth noise {i}", planner.cap * coarse.clamp(0, 1)
        yield f"perturbed margin {i}", 2 * margin * noise(80)[:, 0]


@torch.no_grad()
def hard_window(planner, dose, shifted, area):
    """Mean thresholded IoU over the planning range, per layout."""
    exposure = planner.operator(dose)[:, 1:, None] * planner.gains[:, None, None]
    developed = (exposure >= 1).float().flatten(3)
    overlap = torch.einsum("lkgp,ldp->lkgd", developed, shifted)
    union = developed.sum(-1, keepdim=True) + area[:, None, None, None] - overlap
    return (overlap / union).mean((1, 2, 3))


def free_mask(aligned, shifted, area, steps=800):
    """Best mean IoU over drifts for an arbitrary printable mask."""
    best = torch.zeros_like(area)
    for start in (aligned, shifted.mean(1).view_as(aligned)):
        z = (4 * (start - .5)).requires_grad_(True)
        optimizer = torch.optim.Adam([z], lr=.1)
        score = lambda mask: (lambda o: (o / (mask.sum(1, keepdim=True) + area[:, None] - o)).mean(1))(
            torch.einsum("lp,ldp->ld", mask, shifted))
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            (-score((z * (1 + step / 100)).sigmoid().flatten(1))).sum().backward()
            optimizer.step()
        best = torch.maximum(best, score((z > 0).float().flatten(1)).detach())
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exact_trial/multistart.csv"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)  # torch 2.4.0 CPU logit and logsumexp can return inf with more
    reference = Reference()
    planner = ExactPlanner(reference, device=args.device)
    targets = [reference.geometry(*case) for case in (*VALID_CASES, *WINDOW_VALIDATION_CASES)]
    aligned, shifted, area, prior = planner._prepare(targets)
    rows, summary = [], {}
    for mode, weight in (("exact", None), ("balanced", .35), ("robust", .15), ("window only", 0.)):
        scores = []
        for name, start in starts(planner, targets, aligned, prior):
            dose = planner.plan(targets, weight, start.clamp(4e-4, 3.98))
            window = hard_window(planner, dose, shifted, area).cpu().numpy()
            doses = dose.cpu().numpy().astype(float)
            nominal = np.array([reference.metrics(reference.nominal.forward(d) >= 1, t)["IoU"]
                                for d, t in zip(doses, targets, strict=True)])
            # The objective each mode maximises; exact mode only counts exact patterns.
            value = (np.where(nominal == 1, window, -np.inf) if weight is None
                     else weight * nominal + (1 - weight) * window)
            scores.append(value)
            rows.append(dict(mode=mode, start=name, nominal_IoU=nominal.mean(), window_IoU=window.mean(),
                             exact_layouts=int((nominal == 1).sum()), layouts=len(targets)))
        scores = np.stack(scores)
        summary[mode] = (scores[0].mean(), scores.max(0).mean(), (scores.max(0) - scores[0]).max())
        print(f"{mode:12s} default start {summary[mode][0]:.4f} | best of {len(scores)} per layout "
              f"{summary[mode][1]:.4f} | largest layout gain {summary[mode][2]:.4f}", flush=True)
    print(f"free mask, physics ignored: {free_mask(aligned, shifted, area).mean():.4f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
