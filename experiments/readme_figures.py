"""Figures of the README, drawn from the published tables and the official simulator."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.exact_cnn import FastPlanner
from experiments.exact_dose import ExactPlanner
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import INK, _image, save

OUTPUT = Path("docs/images")
BLUE, GREY, MUTED = "#257de0", "#c3c8ce", "#666666"
PRINTED, MISSING, EXTRA, EMPTY = "#22313f", "#6aabf1", "#ec4647", "#ffffff"
FAST, ROBUST = "Exact window, fast hybrid", "Exact window, robust"


def mean(path, column="IoU", **match):
    with Path(path).open(encoding="utf-8") as stream:
        values = [float(r[column]) for r in csv.DictReader(stream)
                  if all(r[k] == v for k, v in match.items())]
    return sum(values) / len(values)


def printed(ax, mask, target):
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)]
                    for c in (EMPTY, MISSING, EXTRA, PRINTED)], dtype=np.uint8)
    ax.imshow(rgb[2 * mask.astype(int) + target.astype(int)], origin="lower",
              extent=(-20, 20, -20, 20), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color("#c9d2d9")


def plans(reference):
    """Target, print of the benchmark's uniform dose (1.6), planned dose and its print."""
    planner = FastPlanner(ExactPlanner(reference))
    figure, axes = plt.subplots(1, 8, figsize=(16.4, 2.75), layout="constrained",
                                gridspec_kw={"wspace": .02})
    for line, case in zip((axes[:4], axes[4:]), (("rings", 100), ("bowtie", 205)), strict=True):
        target = reference.geometry(*case)
        dose = np.asarray(planner.plan(target)[0], dtype=float).reshape(target.shape)
        titles = ["Target", "Uniform dose prints", "FineWare dose", "FineWare prints"]
        _image(line[0], target, "mask", scalebar=case[0] == "bowtie")
        _image(line[2], dose, "dose")
        for ax, plan in ((line[1], 1.6 * target), (line[3], dose)):
            mask = reference.nominal.forward(plan) >= 1
            printed(ax, mask, target)
            ax.set_xlabel(f"IoU {reference.metrics(mask, target)['IoU']:.3f}", color=INK,
                          fontsize=13)
        for ax, title in zip(line, titles, strict=True):
            ax.set_title(title, color=INK, fontsize=12.5, pad=7)
    marks = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PRINTED, MISSING, EXTRA)]
    figure.legend(marks, ["printed as intended", "missing", "extra"], loc="outside lower center",
                  ncols=3, frameon=False, fontsize=12)
    return figure


def robustness():
    """Mean IoU under the official shift, and in hidden processes with and without a measurement."""
    old, new, worlds = ("results/benchmark.csv", "results/exact_trial/benchmark.csv",
                        "results/worlds/controls.csv")
    shift = {"split": "Process shift"}
    panels = (
        ("Official process shift, 12 layouts\nplanned for the nominal process",
         [("Uniform dose", mean(old, method="Uniform", **shift)),
          ("Physics optimization", mean(old, method="Physics 35", **shift)),
          ("Our earlier hybrid", mean(old, method="Hybrid + window", **shift)),
          ("Fast hybrid, main method", mean(new, method=FAST, **shift)),
          ("Robust mode", mean(new, method=ROBUST, **shift))], 3),
        ("40 simulated processes, hidden from the planner\noutside the official benchmark",
         [("No measurement", mean(worlds, method="No measurement, prior average")),
          ("One test exposure", mean(worlds, method="1 test, flexible")),
          ("Two test exposures", mean(worlds, method="2 tests, fixed other, flexible")),
          ("Process known", mean(worlds, method="Known process"))], 2))
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 3.3), layout="constrained")
    for ax, (title, bars, main) in zip(axes, panels, strict=True):
        for i, (_, value) in enumerate(bars):
            ax.barh(i, value, .58, color=BLUE if i == main else GREY)
            ax.text(value + .015, i, f"{value:.3f}", va="center", color=INK, fontsize=13,
                    fontweight="bold" if i == main else "normal")
        ax.set_yticks(range(len(bars)), [name for name, _ in bars], fontsize=12.5, color=INK)
        ax.tick_params(left=False)
        ax.set(xlim=(0, 1.1), ylim=(len(bars) - .5, -.5), xticks=[0, .5, 1])
        ax.set_xlabel("mean IoU (1 = exact pattern)", color=MUTED, fontsize=11)
        ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=9)
        ax.grid(False)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
    return figure


def main():
    configure_runtime(preferred_threads=1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(plans(Reference()), OUTPUT / "plans.png")
    save(robustness(), OUTPUT / "robustness.png")


if __name__ == "__main__":
    main()
