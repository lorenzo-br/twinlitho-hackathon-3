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
SUBMITTED = "Hybrid + window"
EXAMPLES = (("bowtie", 205), ("rings", 100), ("dots", 103))
FAILURE = ("rings", 103)
DEMO = ("bowtie", 205)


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
    offsets = {EXACT: (0, -17, "center"), BALANCED: (9, 4, "left"), ROBUST: (0, 10, "center")}
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    for ax, (title, xlabel, ylabel, points, fields) in zip(axes, panels, strict=True):
        ours = {r["method"]: tuple(float(r[f]) for f in fields) for r in exact}
        others = np.array([v for name, v in points.items() if name != SUBMITTED and v[0] > .6])
        ax.scatter(*others.T, s=48, color="#9aa7b1", edgecolors="white", label="Other FineWare methods (nominal IoU above 0.6)")
        ax.scatter(*points[SUBMITTED], s=80, color="#f47230", marker="D", edgecolors="white",
                   label=SUBMITTED)
        ax.plot(*np.array(list(ours.values())).T, color="#257de0", lw=2, marker="o", ms=9,
                markeredgecolor="white", label="Exact window (three modes)")
        for name, point in ours.items():
            dx, dy, align = offsets[name]
            label = {EXACT: "Exact", BALANCED: "Balanced", ROBUST: "Robust"}[name]
            ax.annotate(label, point, (dx, dy), textcoords="offset points", ha=align, color=INK,
                        fontsize=9)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.margins(.13, .16)
        style(ax)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3,
                  frameon=False, fontsize=9)
    return figure


def worlds(rows):
    """Mean IoU (dot) and 10th percentile (line end) by world type and planning method."""
    methods, kinds = (list(dict.fromkeys(r[key] for r in rows)) for key in ("method", "kind"))
    figure, axes = plt.subplots(1, len(kinds) + 1, figsize=(13.2, 1.3 + .34 * len(methods)),
                                sharey=True, sharex=True, layout="constrained")
    for ax, kind in zip(axes, (*kinds, "All worlds"), strict=True):
        for y, method in enumerate(methods):
            values = [float(r["IoU"]) for r in rows
                      if r["method"] == method and kind in (r["kind"], "All worlds")]
            mean = np.mean(values)
            ax.plot([np.quantile(values, .1), mean], [y, y], color="#84b9f3", lw=2)
            ax.scatter(mean, y, s=58, color="#257de0", edgecolors="white", zorder=3)
            ax.annotate(f"{mean:.3f}", (1.04, y), xycoords=("axes fraction", "data"), va="center",
                        fontsize=8, color=INK)
        ax.set(title=kind, xlim=(-.03, 1.03), xlabel="IoU", yticks=range(len(methods)),
               yticklabels=methods)
        style(ax)
    axes[0].invert_yaxis()
    figure.suptitle("Closed-loop planning in hidden processes: mean IoU (dot) and 10th percentile "
                    "(line end)", fontsize=12.5, color=INK)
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
    save(digital_twin(reference, args.results, output / "v2"), figures / "virtual_execution.png")
    closed_loop = args.results / "worlds/confirmation.csv"
    rows = read(closed_loop) if closed_loop.exists() else []
    if any("flexible" in r["method"] for r in rows):
        save(worlds(rows), figures / "closed_loop.png")
    else:
        print("closed_loop.png skipped: confirmation.csv has no flexible-beam results")


if __name__ == "__main__":
    main()
