"""Figures and the TwinLitho v2.0 demonstration for the exact planner.

The planner modes are frozen in `exact_trial.py`. This script only displays and executes them.
"""

import argparse
import copy
import csv
from dataclasses import replace
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from experiments.exact_dose import ExactPlanner
from experiments.exact_trial import METHODS
from twinlitho_hackathon import configure_runtime
from twinlitho_hackathon.figures import style
from twinlitho_hackathon.reference import Reference
from twinlitho_hackathon.report import (
    INK, _dose_colorbar, _error, _image, _legend, save, virtual_chart, write_csv, write_json,
)
from twinlitho_hackathon.virtual import demonstrate, instrument_for, settings_for

EXACT, BALANCED, ROBUST = METHODS
FAST = "Exact window, fast hybrid"
SUBMITTED = "Hybrid + window"
EXAMPLES = (("bowtie", 205), ("rings", 100), ("dots", 103))
FAILURE = ("rings", 103)
DEMO = ("bowtie", 205)
ARMS = ("No measurement, prior average", "1 test, flexible", "2 tests, fixed other, flexible",
        "Known process")


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pattern_rows(reference, rows, title):
    """Target, dose, developed pattern and error map for (label, target, dose, model) rows."""
    figure, axes = plt.subplots(len(rows), 4, figsize=(10.8, .5 + 2.25 * len(rows)),
                                layout="constrained")
    for ax, name in zip(axes[0], ("Target", "Optimized dose", "Developed pattern", "Error map"),
                        strict=True):
        ax.set_title(name, color=INK, fontsize=11, pad=7)
    for index, (line, (label, target, dose, model)) in enumerate(zip(axes, rows, strict=True)):
        mask = model.forward(dose) >= 1
        panels = ((target, "mask"), (dose, "dose"), (mask, "mask"), (_error(mask, target), "error"))
        for ax, (data, kind) in zip(line, panels, strict=True):
            _image(ax, data, kind, scalebar=index == 0 and kind == "dose")
        iou = reference.metrics(mask, target)["IoU"]
        line[0].set_ylabel(f"{label}\nIoU {iou:.3f}", rotation=0, labelpad=58, va="center", color=INK)
    _dose_colorbar(figure, axes)
    _legend(figure)
    figure.suptitle(title, fontsize=13.5, color=INK)
    return figure


def tradeoff(results):
    """Fidelity against robustness on the official splits and on the independent audit."""
    exact = read(results / "exact_trial/summary.csv")
    official = {}
    for row in read(results / "benchmark_summary.csv"):
        official.setdefault(row["method"], {})[row["split"]] = float(row["IoU"])
    panels = (
        ("Official splits (12 layouts)", "Mean IoU, nominal", "Mean IoU, process shift",
         {name: (v["Held-out layouts"], v["Process shift"]) for name, v in official.items()},
         ("Held-out layouts", "Process shift")),
        ("Independent audit (32 layouts × 24 perturbations)", "Mean IoU, nominal",
         "Mean IoU, perturbed",
         {r["method"]: (float(r["independent_nominal"]), float(r["stress_mean"]))
          for r in read(results / "robustness_summary.csv")}, ("audit_nominal", "audit_stress")),
    )
    labels = {EXACT: ("Exact", -10, -4, "right"), BALANCED: ("Balanced", 9, 4, "left"),
              ROBUST: ("Robust", 0, 10, "center"), FAST: ("Fast hybrid", 0, -18, "center")}
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for ax, (title, xlabel, ylabel, points, fields) in zip(axes, panels, strict=True):
        ours = {r["method"]: tuple(float(r[f]) for f in fields) for r in exact}
        others = np.array([v for name, v in points.items() if name != SUBMITTED and v[0] > .6])
        ax.scatter(*others.T, s=48, color="#9aa7b1", edgecolors="white",
                   label="Other FineWare methods (nominal IoU above 0.6)")
        ax.scatter(*points[SUBMITTED], s=80, color="#f47230", marker="D", edgecolors="white",
                   label=SUBMITTED)
        ax.plot(*np.array([ours[name] for name in METHODS]).T, color="#257de0", lw=2, marker="o", ms=9,
                markeredgecolor="white", label="Exact window (three modes)")
        ax.scatter(*ours[FAST], s=80, color="#00b894", marker="^", edgecolors="white", zorder=3,
                   label=FAST)
        for name, point in ours.items():
            label, dx, dy, align = labels[name]
            ax.annotate(label, point, (dx, dy), textcoords="offset points", ha=align, color=INK,
                        fontsize=9)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.margins(.13, .16)
        style(ax)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
                  frameon=False, fontsize=9)
    return figure


def worlds(rows, summary, draws=10000):
    """Mean IoU with a 95% bootstrap interval over worlds, by world type and planning method."""
    expected = {r["method"]: r for r in summary}
    kinds = tuple(dict.fromkeys(r["kind"] for r in rows))
    figure, axes = plt.subplots(1, len(kinds) + 1, figsize=(13.2, 3.1), sharey=True, sharex=True,
                                layout="constrained")
    rng = np.random.default_rng(0)
    for y, method in enumerate(ARMS):
        groups = []
        for kind in kinds:
            layouts = {}
            for r in rows:
                if r["method"] == method and r["kind"] == kind:
                    layouts.setdefault(r["world"], []).append(float(r["IoU"]))
            groups.append(np.array([np.mean(v) for v in layouts.values()]))
            assert np.isclose(groups[-1].mean(), float(expected[method][kind]))
        # Worlds are resampled within each kind, as in `worlds.summarize`.
        resampled = [rng.choice(g, (draws, len(g))) for g in groups]
        for ax, values, sample in zip(axes, (*groups, np.concatenate(groups)),
                                      (*resampled, np.concatenate(resampled, 1)), strict=True):
            low, high = np.quantile(sample.mean(1), [.025, .975])
            ax.plot([low, high], [y, y], color="#84b9f3", lw=5,
                    solid_capstyle="butt")
            ax.scatter(values.mean(), y, s=42, color="#257de0", edgecolors="white", zorder=3)
            ax.annotate(f"{values.mean():.3f}\n{low:.2f}–{high:.2f}", (1.04, y),
                        xycoords=("axes fraction", "data"), va="center", fontsize=8, color=INK)
    for ax, title, count in zip(axes, (*kinds, "All worlds"),
                                (*map(len, groups), sum(map(len, groups))), strict=True):
        ax.set(title=f"{title} ({count})", xlim=(0, 1.03), xlabel="IoU", yticks=range(len(ARMS)),
               yticklabels=ARMS)
        style(ax)
    axes[0].set_ylim(len(ARMS) - .5, -.5)
    figure.suptitle("Closed-loop planning in hidden processes: mean IoU and 95% interval over "
                    "worlds (number of worlds)", fontsize=12.5, color=INK)
    return figure


def printability(rows):
    """Certified worst-pixel margin by line width and gap; cells without a proof stay open."""
    presets = tuple(dict.fromkeys(r["preset"] for r in rows))
    widths, gaps = (sorted({float(r[key]) for r in rows}) for key in ("width_nm", "gap_nm"))
    figure, axes = plt.subplots(1, len(presets), figsize=(13.2, 3.9), sharey=True,
                                layout="constrained")
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(.08, .95, 256)), name="margin")
    cmap.set_bad("#e4e4e4")
    for ax, preset in zip(axes, presets, strict=True):
        grid = np.full((len(gaps), len(widths)), np.nan)
        for r in rows:
            if r["preset"] != preset:
                continue
            x, y = widths.index(float(r["width_nm"])), gaps.index(float(r["gap_nm"]))
            margin = float(r["margin"])
            if r["verdict"] == "printable":
                grid[y, x] = margin
            ax.text(x, y, f"{margin:.3f}" if r["verdict"] == "printable" else r["verdict"],
                    ha="center", va="center", fontsize=7.5, color="white" if margin > .19 else INK)
        image = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0,
                          vmax=max(float(r["margin"]) for r in rows))
        ax.set(title=preset, xlabel="Line width (nm)", xticks=range(len(widths)), xticklabels=widths,
               yticks=range(len(gaps)), yticklabels=gaps)
        ax.set_xticks(np.arange(len(widths) + 1) - .5, minor=True)
        ax.set_yticks(np.arange(len(gaps) + 1) - .5, minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Gap (nm)")
    figure.colorbar(image, ax=axes, shrink=.8, pad=.015).set_label("Certified worst-pixel margin")
    figure.suptitle("Printable line and gap widths, dose 0–4 · open = neither printable nor "
                    "impossible is proven", fontsize=12.5, color=INK)
    return figure


def digital_twin(reference, results, output):
    """Write each plan through the v2.0 engine with the instrument and drift of the main demo.

    The v2.0 engine adds the probe width to the scattering core. The instrument-aware plans use
    that effective core; the others keep the benchmark core, like the Hybrid + window demo.
    """
    target, settings = reference.geometry(*DEMO), settings_for(reference, *DEMO)
    aware = copy.copy(reference)
    aware.process = replace(reference.process, core=settings.effective_core)
    aware.nominal = reference.model(aware.process)
    inst = instrument_for(reference.v2, "serpentine")
    half_tick = .5 * inst.tick / (.01 * settings.threshold_uC_cm2 * .5**2 / inst.current)
    rows = [dict(plan=SUBMITTED, **row) for row in read(results / "virtual_summary.csv")]
    for label, source, method, folder in (
        (EXACT, reference, EXACT, "exact"), (BALANCED, reference, BALANCED, "balanced"),
        ("Exact window, instrument-aware", aware, EXACT, "instrument_aware"),
    ):
        dose = ExactPlanner(source).plan([target], METHODS[method])[0].numpy().astype(float)
        # Sub-half-tick doses round to zero dwell; dropping them keeps `skipped` meaningful.
        dose = np.where(dose < half_tick, 0., dose)
        metrics, maps, _, _, developed = demonstrate(reference, target, dose, output / folder)
        inverse = output / folder / "inverse.json"  # the shared helper labels every plan "Hybrid"
        write_json(inverse, json.loads(inverse.read_text(encoding="utf-8")) | dict(score_names=[label]))
        assert np.array_equal(reference.v2.load_result(inverse)[2], dose)
        rows.extend(dict(plan=label, **row) for row in metrics)
        for row in metrics:
            print(f"{label:32s} {row['arm']:24s} planned {row['planned_IoU']:.4f} delivered "
                  f"{row['IoU']:.4f} RMSE {row['rmse']:.4f} skipped {row['skipped']}")
    write_csv(output / "metrics.csv", rows)
    figure = virtual_chart(target, dose, developed, metrics, maps, "serpentine_compensated")
    figure.suptitle("Instrument-aware exact plan · TwinLitho v2.0 · serpentine · bowtie 205 "
                    "(40 × 40 nm)", fontsize=13.5, color=INK)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--twin", action="store_true", help="Rerun the v2.0 demonstration as well.")
    args = parser.parse_args()
    configure_runtime(preferred_threads=1)
    reference, output = Reference(), args.results / "exact_trial"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    planner = ExactPlanner(reference)

    def row(case, method, model, label):
        target = reference.geometry(*case)
        dose = planner.plan([target], METHODS[method])[0].numpy().astype(float)
        return f"{label}\n{case[0]} {case[1]}", target, dose, model

    save(pattern_rows(reference, [row(c, EXACT, reference.nominal, "Nominal") for c in EXAMPLES],
                      "Exact window at the nominal process · 40 × 40 nm"), figures / "examples.png")
    save(pattern_rows(reference, [row(FAILURE, EXACT, reference.shifted(), "Exact mode"),
                                  row(FAILURE, ROBUST, reference.shifted(), "Robust mode")],
                      "Failure case under the official process shift · 40 × 40 nm"),
         figures / "failure_shift.png")
    save(tradeoff(args.results), figures / "fidelity_robustness.png")
    save(worlds(read(args.results / "worlds/controls.csv"),
                read(args.results / "worlds/controls_summary.csv")), figures / "closed_loop.png")
    save(printability(read(args.results / "printability/limits.csv")), figures / "printability.png")
    if args.twin:
        save(digital_twin(reference, args.results, output / "v2"), figures / "virtual_execution.png")


if __name__ == "__main__":
    main()
