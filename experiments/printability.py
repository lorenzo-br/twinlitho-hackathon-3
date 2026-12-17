"""Certified printability limits: which line widths and gaps can any dose map resolve?

A dose with a positive worst-pixel margin proves that a pattern is printable. LP duality proves the
opposite: for any weights w >= 0 with sum 1 over the pixels, no dose in [0, cap] has a margin above
    cap * sum(max(A^T(s w), 0)) - sum(s w),   s = +1 on the target and -1 elsewhere.
A negative bound means that no dose prints the pattern. The softmax weights of the log-sum-exp
solution are near-optimal dual weights, so one solve usually settles the question either way.
"""

import argparse
import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.exact_dose import ExactPlanner
from twinlitho_hackathon.reference import BOWTIES, FAMILIES, Reference
from twinlitho_hackathon.report import write_csv

WIDTHS, GAPS = range(1, 7), (1, 2, 3, 4, 6, 10)  # pixels of 0.5 nm


def preset_reference(reference, preset):
    other = copy.copy(reference)
    p = reference.process
    other.process = replace(reference.scope["PRESETS"][preset], dx=p.dx, dy=p.dy)
    other.nominal = other.model(other.process)
    return other


def grating(width, gap, span=56, start=12):
    """Vertical lines that all have the stated width; a line that does not fit is left out."""
    target = np.zeros((80, 80))
    for left in range(start, start + span - width + 1, width + gap):
        target[start:start + span, left:left + width] = 1
    return target


def dual_bound(reference, dose, target, sharpness=(50, 100, 200, 400, 800, 1600)):
    """Upper bound on the margin of every admissible dose, in float64 with the official adjoint."""
    sign = 2 * target - 1
    slack = sign * (reference.nominal.forward(dose) - 1)
    bounds = []
    for beta in sharpness:
        w = np.exp(-beta * (slack - slack.min()))
        w = sign * w / w.sum()
        bounds.append(reference.process.cap * np.maximum(reference.nominal.adjoint(w), 0).sum() - w.sum())
    return min(bounds)


def novel(seed):
    """Shapes outside every benchmark family: crosses, zigzags, rectangles and checkerboards."""
    rng, target = np.random.default_rng(seed), np.zeros((80, 80))
    kind, width = seed % 4, int(rng.integers(3, 8))
    if kind == 0:
        target[38:38 + width, 12:68] = target[12:68, 38:38 + width] = 1
        target[12:12 + width, 12:68] = 1
    elif kind == 1:
        for x in range(10, 70):
            y = int(31 + 18 * abs(((x - 10) / 14) % 2 - 1))
            target[y:y + width, x] = 1
    elif kind == 2:
        for _ in range(8):
            row, col = rng.integers(10, 55, 2)
            target[row:row + rng.integers(3, 14), col:col + rng.integers(3, 14)] = 1
    else:
        y, x = np.indices((60, 60)) + 10
        target[10:70, 10:70] = (y // (width + 2) + x // (width + 2)) % 2 == 0
    return target


def solve(reference, targets, device):
    planner, margins, doses = ExactPlanner(reference, device=device), [], []
    for i in range(0, len(targets), 60):
        block = planner.max_margin(targets[i:i + 60]).cpu().numpy().astype(float)
        margins.extend(planner.margin(block, targets[i:i + 60]))
        doses.extend(block)
    return np.array(margins), doses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/printability"))
    parser.add_argument("--layouts", type=int, default=60, help="Fresh layouts per family.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)  # torch 2.4.0 CPU logit and logsumexp can return inf with more
    base = Reference()
    families = {f: [base.geometry(f, s) for s in range(3000, 3000 + args.layouts)]
                for f in (*FAMILIES, BOWTIES[0][0])}
    families["novel shapes"] = [novel(s) for s in range(args.layouts)]
    limits, coverage = [], []
    for preset in base.scope["PRESETS"]:
        reference, name = preset_reference(base, preset), " ".join(preset)
        cells = [(w, g) for w in WIDTHS for g in GAPS]
        targets = [grating(w, g) for w, g in cells]
        margins, doses = solve(reference, targets, args.device)
        for (w, g), target, dose, margin in zip(cells, targets, doses, margins, strict=True):
            bound = dual_bound(reference, dose, target)
            verdict = "printable" if margin > 0 else "impossible" if bound < 0 else "open"
            limits.append(dict(preset=name, width_nm=.5 * w, gap_nm=.5 * g, margin=margin,
                               upper_bound=bound, verdict=verdict))
        rows = [r for r in limits if r["preset"] == name]
        print(name, {v: sum(r["verdict"] == v for r in rows) for v in ("printable", "impossible", "open")},
              "largest optimality gap", round(max(r["upper_bound"] - r["margin"] for r in rows), 4))
        for family, layouts in families.items():
            margins, _ = solve(reference, layouts, args.device)
            coverage.append(dict(preset=name, family=family, layouts=len(layouts),
                                 exact=int((margins > 0).sum()), smallest_margin=margins.min()))
        print("   exact", {r["family"]: f"{r['exact']}/{r['layouts']}" for r in coverage[-len(families):]},
              flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "limits.csv", limits)
    write_csv(args.output / "coverage.csv", coverage)
    for r in limits:
        if r["verdict"] != "printable":
            print(f"{r['preset']:13s} w {r['width_nm']:.1f} g {r['gap_nm']:.1f} margin {r['margin']:+.4f} "
                  f"bound {r['upper_bound']:+.4f} {r['verdict']}")


if __name__ == "__main__":
    main()
