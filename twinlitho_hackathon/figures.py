"""Publication-grade figures tied to numerical checks in the walkthrough."""

from dataclasses import replace

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .audit import AUDIT_METHODS, psf_variant
from .benchmark import ANALYTIC, HYBRID, NOMINAL, OFFICIAL, PHYSICS, PRIOR, ROBUST, SUPERVISED
from .report import INK
from .window import FAST_WINDOW, HYBRID_WINDOW

STYLES = {
    PHYSICS: ("#536373", "s"),
    PRIOR: ("#786252", "x"),
    ANALYTIC: ("#b14e78", "h"),
    NOMINAL: ("#2b5d9a", "v"),
    ROBUST: ("#aa5b04", "^"),
    HYBRID: ("#74549c", "D"),
    FAST_WINDOW: ("#16715a", "P"),
    HYBRID_WINDOW: ("#006b86", "o"),
}
TITLES = ("Held-out layouts", "Unseen bowties", "Process shift")


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)


def legend(fig, ax, ncol=3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=ncol, frameon=False, fontsize=9)


def exposure_primer(reference):
    p = reference.process
    base, alt, axis_nm = psf_variant(reference)
    middle = len(axis_nm) // 2
    target = reference.geometry("lines", 1001)
    dose, _ = reference.nominal.inverse(target)
    exposure = reference.nominal.forward(dose)
    row = target.shape[0] // 2
    x = np.arange(target.shape[1]) * p.pitch
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.45), layout="constrained")
    visible = (axis_nm >= 0) & (axis_nm <= 19)
    a.semilogy(axis_nm[visible], base[middle, visible], lw=2, color="#2b5d9a",
               label="Two-Gaussian PSF (official)")
    a.semilogy(axis_nm[visible], alt[middle, visible], lw=2, ls="--", color="#aa5b04",
               label="Long-tail Moffat core")
    a.set(title="Point-spread response per pixel", xlabel="Radius (nm)",
          ylabel="PSF weight per pixel")
    a.legend(frameon=False, fontsize=8)
    b.fill_between(x, 0, 1, where=target[row].astype(bool), step="mid",
                   transform=b.get_xaxis_transform(), color="#dce6ec", label="Target")
    b.plot(x, dose[row], color="#2b5d9a", lw=1.5, label="Planned dose")
    b.plot(x, exposure[row], color="#aa5b04", lw=2, label="Deposited exposure")
    b.axhline(1., color=INK, ls="--", lw=1, label="Development threshold")
    b.set(title="1D cross-section of a line mask", xlabel="Position x (nm)",
          ylabel="Normalized dose / exposure", xlim=(x.min(), x.max()), ylim=(0, 4.2))
    b.legend(frameon=False, fontsize=8, loc="upper right", ncols=2)
    for ax in (a, b):
        style(ax)
    return fig


def hsq_transfer(calibration):
    predicted = calibration["hsq_predicted_dot_nm"]
    measured = calibration["hsq_measured_dot_nm"]
    fig, ax = plt.subplots(figsize=(5.3, 2.7), layout="constrained")
    ax.barh([1, 0], [measured, predicted], color=["#2b5d9a", "#aa5b04"], height=.48)
    for position, value in enumerate((predicted, measured)):
        ax.text(value + .14, position, f"{value:.2f} nm", va="center", color=INK)
    ax.set(xlim=(0, max(measured, predicted) * 1.24), yticks=[0, 1],
           yticklabels=["Two-line fit prediction", "Published dot diameter"],
           title="Line-to-dot calibration transfer in HSQ", xlabel="Diameter (nm)")
    style(ax)
    return fig


def training_progress(history, entries):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.4, 3.65), layout="constrained")
    colors = {SUPERVISED: "#65717e", NOMINAL: "#2b5d9a", ROBUST: "#aa5b04"}
    for ax, field, title in zip(axes, ("val_nominal", "val_shifted"),
                                 ("Nominal validation", "Shifted validation"), strict=True):
        for entry in entries:
            name, epoch = entry["method"], entry["epoch"]
            data = [r for r in history if r["method"] == name]
            ax.plot([r["epoch"] for r in data], [r[field] for r in data],
                    lw=1.7, color=colors[name], label=name)
            ax.scatter(epoch, next(r[field] for r in data if r["epoch"] == epoch),
                       s=64, color=colors[name], edgecolor="white", linewidth=1, zorder=3)
        ax.set(title=title, xlabel="Epoch", ylabel="Mean IoU", ylim=(0, 1),
               xticks=[1, 4, 7, 10, 13, 16, 18])
        style(ax)
    legend(fig, axes[0])
    return fig


def policy_heatmaps(rows, best):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.65), layout="constrained")
    values = [r["objective"] for r in rows if r["method"] in best]
    low, high = min(values) - .001, max(values) + .001
    mesh = None
    for ax, method in zip(axes, (FAST_WINDOW, HYBRID_WINDOW), strict=True):
        data = [r for r in rows if r["method"] == method]
        weights = sorted({r["nominal_weight"] for r in data})
        tolerances = sorted({r["nominal_tolerance"] for r in data})
        lookup = {(r["nominal_weight"], r["nominal_tolerance"]): r["objective"] for r in data}
        matrix = np.array([[lookup[w, t] for t in tolerances] for w in weights])
        mesh = ax.imshow(matrix, cmap="YlGnBu", vmin=low, vmax=high, aspect="auto")
        for y, weight in enumerate(weights):
            for x, tol in enumerate(tolerances):
                value = matrix[y, x]
                ax.text(x, y, f"{value:.3f}", ha="center", va="center",
                        color="white" if value > (low + high) / 2 else INK)
                if (weight, tol) == (best[method]["nominal_weight"], best[method]["nominal_tolerance"]):
                    ax.add_patch(Rectangle((x - .46, y - .45), .92, .90, fill=False,
                                           lw=2.2, color="#e99d27"))
        ax.set(title=method, xticks=range(len(tolerances)), yticks=range(len(weights)),
               xticklabels=[f"{x:.3f}" for x in tolerances], yticklabels=weights,
               xlabel="Nominal IoU drop tolerance ε", ylabel="Nominal weight")
    fig.colorbar(mesh, ax=axes, shrink=.78, label="Validation selection objective")
    return fig


def accuracy_speed(summary):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.85), layout="constrained", sharex=True)
    for ax, split, title in zip(axes, OFFICIAL, TITLES, strict=True):
        for name, (color, marker) in STYLES.items():
            row = next(r for r in summary if (r["split"], r["method"]) == (split, name))
            ax.scatter(row["ms"], row["IoU"], s=68, color=color, marker=marker, label=name,
                       edgecolors="white", linewidth=.6)
        ax.set(title=title, xscale="log", xlabel="Inference time (ms, log scale)", ylabel="Mean IoU")
        style(ax)
    legend(fig, axes[0])
    return fig


def paired_effects(rows):
    fig, ax = plt.subplots(figsize=(8.4, 3.5), layout="constrained")
    for method, offset in ((FAST_WINDOW, -.13), (HYBRID_WINDOW, .13)):
        data = [r for r in rows if r["method"] == method]
        center = np.array([r["delta"] for r in data])
        low = [r["ci_low"] for r in data]
        high = [r["ci_high"] for r in data]
        positions = np.arange(len(data)) + offset
        color, marker = STYLES[method]
        ax.hlines(positions, low, high, color=color, lw=1.5)
        ax.scatter(center, positions, marker=marker, color=color, s=42, label=method, zorder=3)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.set(yticks=range(3), yticklabels=TITLES, xlabel="Paired IoU difference vs. Hybrid",
           title="Per-layout paired IoU differences (95% stratified bootstrap CI)")
    ax.invert_yaxis()
    style(ax)
    legend(fig, ax, 2)
    return fig


def process_sweeps(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True, layout="constrained")
    labels = (("gain", "Exposure gain multiplier", 1.),
              ("core", "Core σ multiplier", 1.),
              ("drift x", "Additional x-drift (nm)", 0.))
    for ax, (axis, title, nominal) in zip(axes, labels, strict=True):
        for method in AUDIT_METHODS:
            values = {}
            for row in rows:
                if row["axis"] == axis and row["method"] == method:
                    values.setdefault(row["value"], []).append(row["IoU"])
            x, means = zip(*[(x, np.mean(values[x])) for x in sorted(values)], strict=True)
            color, marker = STYLES[method]
            ax.plot(x, means, color=color, marker=marker, ms=4, lw=1.5, label=method)
        ax.axvline(nominal, ls="--", lw=.85, color="#778899")
        ax.set(xlabel=title, ylim=(0, 1))
        style(ax)
    axes[0].set_ylabel("Mean IoU across 32 audit layouts")
    legend(fig, axes[0])
    return fig


def audit_distribution(rows, summary):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.9, 4.0), layout="constrained")
    for index, r in enumerate(summary):
        method = r["method"]
        group = sorted(row["IoU"] for row in rows if row["axis"] == "joint" and row["method"] == method)
        color, marker = STYLES[method]
        a.step(group, np.arange(1, len(group) + 1) / len(group), where="post", color=color,
               lw=1.55, label=method)
        b.plot([r["independent_nominal"], r["shape_iou"]], [index, index],
               marker=marker, color=color, lw=1.6, alpha=.9)
        b.scatter(r["independent_nominal"], index, marker=marker, s=65,
                  facecolor="white", edgecolors=color, zorder=4)
    a.set(xlabel="IoU under joint perturbations", ylabel="Empirical CDF (fraction ≤ IoU)",
          title="24 joint LHS perturbations × 32 layouts", xlim=(0, 1), ylim=(0, 1.01))
    b.set(yticks=range(len(summary)), yticklabels=[r["method"] for r in summary],
          title="PSF-shape transfer sensitivity", xlabel="Mean IoU (open = official Gaussian, filled = Moffat)",
          xlim=(0, 1.03))
    b.invert_yaxis()
    for ax in (a, b):
        style(ax)
    legend(fig, a)
    return fig


def failure_diagnostics(reference, maps, failure):
    family, seed = failure["family"], failure["seed"]
    target = reference.geometry(family, seed)
    p, q = reference.process, reference.shifted().process
    variants = (("Nominal", p), ("Gain only", replace(p, gain=q.gain)),
                ("Core only", replace(p, core=q.core)), ("Drift only", replace(p, dx=q.dx, dy=q.dy)),
                ("Gain + core", replace(p, gain=q.gain, core=q.core)),
                ("Combined", q))
    records, energies = [], {}
    truth = target.astype(bool)
    methods = (HYBRID, HYBRID_WINDOW, ROBUST)
    for name in methods:
        dose = maps[OFFICIAL[0], family, seed, name][1]
        for scenario, process in variants:
            exposure = reference.model(process).forward(dose)
            energies[name, scenario] = exposure
            developed = exposure >= 1
            records.append(dict(
                method=name, scenario=scenario,
                IoU=reference.metrics(developed, target)["IoU"],
                recall=float((developed & truth).sum() / truth.sum()),
                unintended=int((developed & ~truth).sum()),
                target_peak=float(exposure[truth].max()),
                global_peak=float(exposure.max()),
            ))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.9, 4.0), layout="constrained")
    valid = np.flatnonzero(target.sum(axis=1) == target.sum(axis=1).max())
    row_index = valid[len(valid) // 2]
    x = np.arange(target.shape[1]) * p.pitch
    a.fill_between(x, 0, 1, where=truth[row_index], step="mid",
                   transform=a.get_xaxis_transform(), color="#dce6ec", label="Target band")
    a.plot(x, energies[HYBRID_WINDOW, "Nominal"][row_index], color="#536373", ls="--",
           label="Hybrid + window (nominal)")
    for index, name in enumerate(methods):
        color = STYLES[name][0]
        a.plot(x, energies[name, "Combined"][row_index], color=color, lw=1.8, label=f"{name} (shifted)")
        data = [r for r in records if r["method"] == name]
        b.barh(np.arange(len(data)) + (index - 1) * .24, [r["IoU"] for r in data],
               height=.22, color=color, label=name)
    a.axhline(1, color=INK, ls=":", lw=1.2)
    comb_hw = next(r for r in records if r["method"] == HYBRID_WINDOW and r["scenario"] == "Combined")
    a.text(.025, .96, f"Shifted hybrid global peak {comb_hw['global_peak']:.3f}",
           transform=a.transAxes, va="top", color=STYLES[HYBRID_WINDOW][0], fontsize=8)
    a.set(title=f"{family} {seed} · cross-section at row {row_index}", xlabel="Position x (nm)",
          ylabel="Deposited exposure", ylim=(0, max(float(line.max()) for line in energies.values()) * 1.32))
    b.set(title="Isolated vs. combined perturbation effects", xlabel="IoU", xlim=(0, 1),
          yticks=np.arange(len(variants)), yticklabels=[scenario for scenario, _ in variants])
    b.invert_yaxis()
    for ax in (a, b):
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    return records, fig


def recipe_consequences(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35), layout="constrained")
    for ax, field, label in zip(axes[:2], ("rmse", "IoU"), ("Delivered dose RMSE", "Developed pattern IoU"),
                                strict=True):
        for order, color, ls, marker, z in (
            ("serpentine", "#006b86", "-", "o", 3), ("raster", "#74549c", "--", "s", 4),
        ):
            reduced = [r for r in rows if r["arm"].startswith(order + "_")]
            first = next(r[field] for r in reduced if r["arm"].endswith("_direct"))
            after = next(r[field] for r in reduced if r["arm"].endswith("_compensated"))
            ax.plot([0, 1], [first, after], color=color, ls=ls, lw=2.0,
                    marker=marker, ms=6, zorder=z, label=order.capitalize())
        ax.set(ylabel=label, xticks=[0, 1], xticklabels=["Direct", "Compensated"])
        style(ax)
    # Panel 3: blanked inter-shot deflection travel distance shows why serpentine matters physically.
    ax3 = axes[2]
    arms = ("raster_direct", "serpentine_direct", "raster_compensated", "serpentine_compensated")
    labels = ("Raster\ndirect", "Serpentine\ndirect", "Raster\ncomp.", "Serpentine\ncomp.")
    colors = ("#74549c", "#006b86", "#9a7ec2", "#2b90a8")
    lookup = {r["arm"]: r["total_move_nm"] for r in rows}
    vals = [lookup[a] for a in arms]
    bars = ax3.bar(range(len(arms)), vals, color=colors, width=.62)
    for bar, v in zip(bars, vals, strict=True):
        ax3.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * .02, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=8, color=INK)
    ax3.set(ylabel="Blanked beam travel (nm)", xticks=range(len(arms)), xticklabels=labels,
            ylim=(0, max(vals) * 1.18))
    style(ax3)
    legend(fig, axes[0], 2)
    return fig
