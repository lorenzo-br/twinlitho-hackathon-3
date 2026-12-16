"""Figures and machine-readable reports for the TwinLitho notebook."""

import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .benchmark import HYBRID, NOMINAL, OFFICIAL, PHYSICS, PRIOR, ROBUST, UNIFORM
from .window import FAST_WINDOW, HYBRID_WINDOW

INK = "#122335"
ACCENT = "#007b75"
ERR_COLORS = ("#298bc2", "#e8edf1", "#c64048")
ERROR_CMAP = ListedColormap(ERR_COLORS)
ERROR_NORM = BoundaryNorm([-1.5, -.5, .5, 1.5], 3)


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                          encoding="utf-8")


def save(figure, path):
    figure.savefig(path, dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.14)


def benchmark_chart(summary):
    figure, axes = plt.subplots(1, 3, figsize=(12.6, 5.4), sharey=True, layout="constrained")
    titles = ("Held-out layouts", "Unseen bowties", "Process shift")
    for ax, split, title in zip(axes, OFFICIAL, titles, strict=True):
        rows = [r for r in summary if r["split"] == split]
        ax.set_axisbelow(True)
        for pos, row in enumerate(rows):
            method = row["method"]
            color = {
                HYBRID_WINDOW: "#006b86",
                FAST_WINDOW: "#16715a",
                HYBRID: "#74549c",
                ROBUST: "#aa5b04",
                PRIOR: "#8899a6",
                PHYSICS: "#536373",
            }.get(method, "#b5c5d0")
            ax.barh(pos, row["IoU"], color=color, height=.62)
            ax.text(row["IoU"] + .016, pos, f'{row["IoU"]:.3f}', va="center", fontsize=8, color=INK)
        ax.set(title=f"{title} · n={rows[0]['n']}", yticks=range(len(rows)),
               yticklabels=[r["method"] for r in rows], xlim=(0, 1.13),
               xticks=np.arange(5) / 4, xlabel="Mean IoU")
        ax.grid(axis="x", alpha=.25)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    figure.suptitle("Pattern fabrication fidelity across methods (official splits)", fontsize=14, color=INK)
    return figure


def _image(ax, data, kind, scalebar=False):
    extent = (-20, 20, -20, 20)
    if kind == "dose":
        ax.imshow(data, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=4,
                  interpolation="nearest")
    elif kind == "error":
        ax.imshow(data, origin="lower", extent=extent, cmap=ERROR_CMAP, norm=ERROR_NORM,
                  interpolation="nearest")
    else:
        ax.imshow(data, origin="lower", extent=extent, cmap="gray_r", vmin=0, vmax=1,
                  interpolation="nearest")
    if scalebar:
        bar_color = "white" if kind == "dose" else INK
        ax.plot([-17.5, -7.5], [-16.8, -16.8], color=bar_color, lw=2.0)
        ax.text(-12.5, -15.3, "10 nm", color=bar_color, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_color("#c8d3da")


def _error(mask, target):
    return mask.astype(int) - target.astype(int)


def _legend(figure):
    figure.legend(handles=[
        Patch(color=ERR_COLORS[0], label="Missed exposure (underexposed)"),
        Patch(color=ERR_COLORS[1], label="Exact match"),
        Patch(color=ERR_COLORS[2], label="Unintended exposure (overexposed)"),
    ], loc="outside lower center", ncols=3, frameon=False, fontsize=9)


def _dose_colorbar(figure, axes):
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 4), cmap="viridis"),
                          ax=axes, shrink=.72, ticks=[0, 1, 2, 3, 4], pad=.03)
    bar.set_label("Normalized dose (threshold units)")
    return bar


def examples(rows, maps, failure, method=HYBRID_WINDOW):
    available = {r["method"] for r in rows}
    chosen_method = method if method in available else HYBRID
    keys, labels = [], []
    for split, label in zip(OFFICIAL[:2], ("Held-out median", "Unseen bowtie median"), strict=True):
        pool = [r for r in rows if r["split"] == split and r["method"] == chosen_method]
        median = np.median([r["IoU"] for r in pool])
        chosen = min(pool, key=lambda row: abs(row["IoU"] - median))
        keys.append((chosen["split"], chosen["family"], chosen["seed"], chosen_method))
        labels.append(f'{label}\n{chosen["family"]} {chosen["seed"]}\nIoU {chosen["IoU"]:.3f}')
    fail_method = failure["method"]
    keys.append((failure["split"], failure["family"], failure["seed"], fail_method))
    labels.append(f'Failure case\n{failure["family"]} {failure["seed"]}\nIoU {failure["IoU"]:.3f}')
    figure, axes = plt.subplots(3, 4, figsize=(10.8, 7.2), layout="constrained")
    for ax, title in zip(axes[0], ("Target", "Optimized dose", "Developed pattern", "Error map"),
                         strict=True):
        ax.set_title(title, color=INK, fontsize=11, pad=7)
    for row_idx, (row, key, label) in enumerate(zip(axes, keys, labels, strict=True)):
        target, dose, _, mask = maps[key]
        for col_idx, (ax, data, kind) in enumerate(zip(
            row, (target, dose, mask, _error(mask, target)), ("mask", "dose", "mask", "error"),
            strict=True,
        )):
            _image(ax, data, kind, scalebar=(row_idx == 0 and col_idx == 1))
        row[0].set_ylabel(label, rotation=0, labelpad=52, va="center", color=INK)
    _dose_colorbar(figure, axes)
    _legend(figure)
    figure.suptitle(f"Target-to-development examples ({chosen_method}) · 40 × 40 nm, origin=lower",
                    fontsize=13.5, color=INK)
    return figure


def virtual_chart(target, planned, developed_plan, _summary, maps, selected):
    order = selected.split("_")[0]
    figure, axes = plt.subplots(3, 4, figsize=(10.8, 7.1), layout="constrained")
    for ax, title in zip(axes[0], ("Commanded dose", "Delivered dose", "Developed pattern", "Error map"),
                         strict=True):
        ax.set_title(title, color=INK, fontsize=11, pad=7)
    arms = [
        ("Continuous plan", planned, planned, developed_plan),
        *[(label, maps[key]["command_dose"], maps[key]["delivered_dose"], maps[key]["developed"])
          for label, key in (("With drift", f"{order}_direct"), ("Compensated", f"{order}_compensated"))],
    ]
    for row_idx, (row, (label, command, delivered, mask)) in enumerate(zip(axes, arms, strict=True)):
        for col_idx, (ax, data, kind) in enumerate(zip(
            row, (command, delivered, mask, _error(mask, target)), ("dose", "dose", "mask", "error"),
            strict=True,
        )):
            _image(ax, data, kind, scalebar=(row_idx == 0 and col_idx == 0))
        row[0].set_ylabel(label, rotation=0, labelpad=52, va="center", color=INK)
    _dose_colorbar(figure, axes)
    _legend(figure)
    figure.suptitle(f"TwinLitho v2.0 digital twin · {order} · bowtie 205 (40 × 40 nm, origin=lower)",
                    fontsize=13.5, color=INK)
    return figure


def markdown_table(rows, columns):
    def value(row, key, formatting):
        item = row[key]
        if item is None:
            return "—"
        return format(item, formatting)

    header = "| " + " | ".join(label for key, label, fmt in columns) + " |"
    border = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(value(row, key, fmt) for key, label, fmt in columns) + " |"
            for row in rows]
    return "\n".join((header, border, *body))


METRIC_COLUMNS = (
    ("method", "Method", "s"), ("IoU", "IoU", ".3f"), ("Dice", "Dice", ".3f"),
    ("edge_nm", "Contour (nm)", ".3f"), ("missing_contour", "Missing contours", "d"),
    ("mean_dose", "Mean dose", ".3f"), ("ms", "Time (ms)", ".2f"),
    ("delta_IoU", "Δ IoU vs. Physics 35", "+.3f"),
)
TWIN_COLUMNS = (
    ("arm", "Recipe", "s"), ("rmse", "Dose RMSE", ".4f"), ("IoU", "Target IoU", ".3f"),
    ("quantized_target_IoU", "Quantization-only IoU", ".3f"),
    ("transfer_IoU", "Plan IoU", ".3f"), ("estimated_us", "Duration (µs)", ".2f"),
    ("total_move_nm", "Travel (nm)", ".0f"), ("commands", "Shots", "d"),
    ("skipped", "Skipped", "d"), ("clipped", "Clipped", "d"),
)


def failure_note(failure, fault_rows):
    robust = next(row for row in fault_rows if row["method"] == ROBUST and row["scenario"] == "Combined")
    peak = failure["global_best_exposure"]
    peak_note = (f"The global peak stayed below the development threshold ({peak:.3f} vs. 1.0)."
                 if peak < 1.0 else f"The global peak reached {peak:.3f} at a threshold of 1.0.")
    return (
        f'The worst official case by the missed-pixel tie-break for `{failure["method"]}` was '
        f'**{failure["family"]} {failure["seed"]}** ({failure["split"]}). Its IoU fell from '
        f'{failure["nominal_IoU"]:.3f} to {failure["IoU"]:.3f}, with '
        f'{failure["missed"]}/{failure["target_pixels"]} missed target pixels and '
        f'{failure["unintended"]} unintended pixels. {peak_note} '
        f'`{ROBUST}` reached IoU {robust["IoU"]:.3f} on the same shifted target.'
    )


def interpretation(summary, failure, fault_rows, twin_rows, selected):
    means = {(r["split"], r["method"]): r for r in summary}
    primary = HYBRID_WINDOW if (OFFICIAL[0], HYBRID_WINDOW) in means else HYBRID
    lines = []
    for split in OFFICIAL:
        best, fast, physics, uniform = (
            means[split, method] for method in (primary, FAST_WINDOW, PHYSICS, UNIFORM)
        )
        lines.append(
            f'- **{split}** · `{primary}` IoU {best["IoU"]:.3f} ({best["ms"]:.1f} ms) and '
            f'`{FAST_WINDOW}` IoU {fast["IoU"]:.3f} ({fast["ms"]:.1f} ms), vs. '
            f'`{PHYSICS}` {physics["IoU"]:.3f} ({physics["ms"]:.1f} ms) and '
            f'`{UNIFORM}` {uniform["IoU"]:.3f}. Paired gain over `{PHYSICS}`: '
            f'{best["delta_IoU"]:+.3f} (95% stratified bootstrap CI '
            f'[{best["ci_low"]:+.3f}, {best["ci_high"]:+.3f}]).'
        )
    if (OFFICIAL[0], PRIOR) in means:
        prior_nom = means[OFFICIAL[0], PRIOR]["IoU"]
        cnn_nom = means[OFFICIAL[0], NOMINAL]["IoU"]
        lines.append(
            f'- **Ablation isolation (Held-out)** · `{PRIOR}` (0 parameters, 0 steps) achieves '
            f'IoU {prior_nom:.3f}, and the 1,505-parameter `{NOMINAL}` adds '
            f'{cnn_nom - prior_nom:+.3f} IoU in {means[OFFICIAL[0], NOMINAL]["ms"]:.1f} ms.'
        )
    lines += ["", "### Robustness and failure analysis", ""]
    for method in (PHYSICS, PRIOR, NOMINAL, ROBUST, HYBRID, FAST_WINDOW, HYBRID_WINDOW):
        if (OFFICIAL[0], method) not in means:
            continue
        nominal, shifted = (means[split, method]["IoU"] for split in (OFFICIAL[0], OFFICIAL[2]))
        missing = means[OFFICIAL[2], method]["missing_contour"]
        lines.append(
            f"- **{method}** · Process-shift IoU {shifted:.3f} (drop {nominal - shifted:.3f} vs. "
            f"nominal; missing contours {missing}/{means[OFFICIAL[2], method]['n']})."
        )
    bow = means[OFFICIAL[1], primary]
    lines.extend([
        "",
        f'On unseen bowties, `{primary}` exposed {bow["gap_exposed_fraction"]:.1%} of critical '
        f'central-gap pixels with {bow["bridged"]}/{bow["n"]} bridged cavities (4-connectivity).',
        "",
        failure_note(failure, fault_rows),
    ])
    order = selected.split("_")[0]
    plain, corrected = [next(r for r in twin_rows if r["arm"] == f"{order}_{name}")
                        for name in ("direct", "compensated")]
    raster_comp = next(r for r in twin_rows if r["arm"] == "raster_compensated")
    serp_comp = next(r for r in twin_rows if r["arm"] == "serpentine_compensated")
    travel_drop = 100.0 * (1.0 - serp_comp["total_move_nm"] / max(raster_comp["total_move_nm"], 1e-9))
    lines.extend([
        "", "### Virtual digital twin execution (v2.0)", "",
        f'The reimported inverse plan had forward IoU {plain["planned_IoU"]:.4f}. '
        f'The direct quantized recipe had IoU {plain["quantized_target_IoU"]:.4f} at zero '
        'additional trajectory drift.',
        "",
        f'Along the **{order}** trajectory, fiducial-based drift compensation reduced delivered '
        f'dose RMSE from {plain["rmse"]:.4f} to {corrected["rmse"]:.4f} and raised developed IoU '
        f'from {plain["IoU"]:.3f} to {corrected["IoU"]:.3f} (skipped min-dwell points: '
        f'{corrected["skipped"]}, clipped: {corrected["clipped"]}). The exported recipe '
        f'**{selected}** was selected before viewing ground-truth drift via fiducial-predicted '
        f'RMSE. Across scan orders, serpentine reduced blanked beam deflection travel by '
        f'{travel_drop:.1f}% compared to raster ({serp_comp["total_move_nm"]:.0f} nm vs. '
        f'{raster_comp["total_move_nm"]:.0f} nm).',
    ])
    return "\n".join(lines)
