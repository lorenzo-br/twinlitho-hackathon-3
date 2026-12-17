"""Render the overall comparison from the frozen decision and its completed evidence."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from .overall_protocol import CONFIRM_SEED, SEEDS
from .overall_trial import ranking_rows
from twinlitho_hackathon.benchmark import OFFICIAL, ROBUST
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import FAST_WINDOW, HYBRID_WINDOW


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def fmt(value, n=3):
    return f"{float(value):.{n}f}"


def delta(value, n=5):
    return f"{float(value):+.{n}f}".replace("-", "−")


def chart(path, rows, frontier, highlighted):
    quality = np.asarray([float(row["quality"]) for row in rows])
    keep = [row for row in rows if float(row["quality"]) >= quality.max() - .13]
    fig, ax = plt.subplots(figsize=(9.8, 5.6), layout="constrained")
    fig.patch.set_facecolor("#fbfcfa")
    ax.set_facecolor("#fbfcfa")
    ax.scatter([float(row["ms"]) for row in keep], [float(row["quality"]) for row in keep],
               s=58, facecolor="#8db3ad", edgecolor="#4d746f", zorder=3)
    front = [row for row in frontier if float(row["quality"]) >= quality.max() - .13]
    ax.plot([float(row["ms"]) for row in front], [float(row["quality"]) for row in front],
            linestyle="--", lw=1.4, color="#50746e", label="Quality-latency frontier")
    positions = ((10, -18), (10, 12), (-10, 10), (10, -13))
    labels = {row["method"]: row for row in keep}
    for i, name in enumerate(highlighted):
        row = labels.get(name)
        if row is None:
            continue
        x, y = float(row["ms"]), float(row["quality"])
        offset = positions[i % len(positions)]
        ax.scatter(x, y, color="#005b59" if i == 0 else "#a65428", s=92, zorder=4)
        ax.annotate(name, (x, y), xytext=offset, textcoords="offset points",
                    ha="right" if offset[0] < 0 else "left", fontsize=9.5, color="#163538")
    ax.set_xscale("log")
    ax.margins(x=.22, y=.20)
    ax.set_xlabel("CPU latency per layout (ms, log scale)")
    ax.set_ylabel("Aggregate quality before latency penalty")
    ax.set_title("FineWare fidelity and latency", loc="left", weight="bold", color="#163538")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=.21, linewidth=.7)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def family_table(out):
    collected = []
    for phase in ("typical", "severe"):
        records = [load(out / f"{phase}_{seed}.npz") for seed in SEEDS]
        for method in records[0]["names"]:
            for family in dict.fromkeys(records[0]["family"]):
                nom, stress, failure = [], [], []
                for record in records:
                    index = list(record["names"]).index(method)
                    mask = record["family"] == family
                    values = record["shifted"][index, mask]
                    nom.append(float(record["nominal"][index, mask].mean()))
                    stress.append(float(values.mean()))
                    failure.append(float((values == 0.).mean()))
                collected.append(dict(method=str(method), phase=phase, family=str(family), nominal=np.mean(nom),
                                      stressed=np.mean(stress), no_overlap_fraction=np.mean(failure)))
    write_csv(out / "family_breakdown.csv", collected)


def virtual_interval(out, candidate, baseline):
    paired = defaultdict(dict)
    for row in read(out / "virtual_pairs.csv"):
        if row["mode"] == "compensated" and row["method"] in (candidate, baseline):
            key = tuple(row[field] for field in ("family", "layout_seed", "seed", "profile"))
            paired[key][row["method"]] = float(row["IoU"])
    layouts = defaultdict(list)
    for (family, layout, _, _), results in paired.items():
        layouts[family, layout].append(results[candidate] - results[baseline])
    groups = defaultdict(list)
    for (family, _), values in layouts.items():
        groups[family].append(np.mean(values))
    rng = np.random.default_rng(322)
    draws = [rng.choice(values, size=(10000, len(values))) for values in groups.values()]
    return np.quantile(np.concatenate(draws, axis=1).mean(axis=1), (.025, .975))


def report(out):
    decision = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    frozen = json.loads((out / "shortlist.json").read_text(encoding="utf-8"))
    rows = read(out / "ranking.csv")
    lookup = {row["method"]: row for row in rows}
    chosen, top = (lookup[decision[key]] for key in ("recommended", "max_utility"))
    intervals = {(r["candidate"], r["baseline"], r["metric"]): r for r in read(out / "paired_intervals.csv")}
    sensitivity = Counter(r["recommended"] for r in read(out / "ranking_sensitivity.csv"))
    as_third = ranking_rows([[load(out / f"{part}_{CONFIRM_SEED}.npz") for part in ("typical", "severe")]])
    write_csv(out / "third_seed_ranking.csv", as_third)
    family_table(out)
    chart(out / "pareto.png", rows, read(out / "pareto.csv"),
          tuple(dict.fromkeys((chosen["method"], top["method"], HYBRID_WINDOW, ROBUST))))
    virtual = {(r["method"], r["mode"]): r for r in read(out / "virtual_summary.csv")}
    official = {(r["method"], r["split"]): r for r in read(out / "official_summary.csv")}
    report_lines = [
        "# FineWare model comparison", "",
        f'**The balanced protocol selected {chosen["method"]}.** '
        f'It achieved utility {fmt(chosen["utility"], 4)}, quality {fmt(chosen["quality"], 4)}, '
        f'and a weighted median latency of {fmt(chosen["ms"], 1)} ms per layout on one CPU thread.',
        "",
    ]
    if chosen["method"] != top["method"]:
        report_lines += [
            f'{top["method"]} attained the highest utility ({fmt(top["utility"], 4)}). The protocol '
            f'favored {chosen["method"]} on latency within the specified performance tolerances.', "",
        ]
    report_lines += [
        f'We screened {len(frozen["screened"])} methods and advanced {len(rows)} to independent confirmation. '
        'Confirmation used 80 layouts with 32 perturbations and 40 layouts with 20 more severe perturbations. '
        'Both primary seeds were scored on both partitions. [Protocol](../../docs/OVERALL_PROTOCOL.md)', "",
        "## Confirmation results", "",
        "| Method | Nominal IoU | Novel IoU | Stress IoU | Stress p10 | Alternate PSF | CPU ms | Utility |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        report_lines.append("| " + " | ".join((row["method"], *(fmt(row[k]) for k in
                            ("nominal", "novel", "stressed", "p10", "alternate_psf")),
                            fmt(row["ms"], 1), fmt(row["utility"], 4))) + " |")
    report_lines += [
        "", "[Quality-latency chart](pareto.png) | [Full ranking](ranking.csv) | [Results by family](family_breakdown.csv)",
        "", "## Paired comparisons and sensitivity", "",
    ]
    for baseline in dict.fromkeys((HYBRID_WINDOW, ROBUST, decision["nearest"])):
        if chosen["method"] == baseline:
            continue
        interval = intervals[chosen["method"], baseline, "utility"]
        diff = float(chosen["utility"]) - float(lookup[baseline]["utility"])
        report_lines.append(
            f'- Compared with {baseline}, utility differed by **{delta(diff)}**, '
            f'with a paired 95% interval from {delta(interval["ci_low"])} to {delta(interval["ci_high"])}.'
        )
    report_lines.append(
        f"- Across {sensitivity.total()} combinations of weights and latency cost, the protocol selected "
        + ", ".join(f"{name} in {count} cases" for name, count in sensitivity.most_common()) + "."
    )
    third = [(row["method"], fmt(row["utility"], 4)) for row in as_third]
    report_lines += [
        "- Third-seed utilities were " + ", ".join(f"{name} {score}" for name, score in third) + ".",
        "", "[Paired intervals](paired_intervals.csv) | [Sensitivity](ranking_sensitivity.csv) | [Third seed](third_seed_ranking.csv)",
        "", "## Official splits and virtual execution", "",
        "| Method | Held-out layouts | Bowties | Official shift | Compensated IoU | Virtual p10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in decision["finalists"]:
        virt = virtual[name, "compensated"]
        report_lines.append("| " + " | ".join((name, *(fmt(official[name, split]["IoU"]) for split in OFFICIAL),
                                                fmt(virt["delivered_IoU"]), fmt(virt["p10_delivered_IoU"]))) + " |")
    virtual_low, virtual_high = virtual_interval(out, ROBUST, HYBRID_WINDOW)
    report_lines += [
        "", f'We simulated {virtual[chosen["method"], "compensated"]["n"]} compensated writes per method '
        'using matched drift trajectories within each pair. Inference latency excludes virtual execution. '
        'The recipe files record dwell and quantization constraints. The virtual IoU difference between '
        f'the Robust CNN and the hybrid had a paired 95% interval from {delta(virtual_low, 3)} to '
        f'{delta(virtual_high, 3)}, obtained by resampling the 12 layouts within families.',
        "", "[Supplementary benchmark CSV](benchmark.csv) | [Detailed official metrics](official_summary.csv) | "
        "[Virtual executions](virtual_pairs.csv) | [Example recipes](recipes)",
        "", "## Submission decision", "",
        f'Hybrid + window led nominal fidelity with IoU {fmt(official[HYBRID_WINDOW, OFFICIAL[0]]["IoU"])} '
        f'on official held-out layouts and {fmt(official[HYBRID_WINDOW, OFFICIAL[1]]["IoU"])} on bowties. '
        'The inverse-dose benchmark is the primary challenge task. The virtual extension characterizes '
        'the method under simulated drift. [Challenge brief]'
        '(https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)',
        "",
        f'Window search reached {fmt(official[FAST_WINDOW, OFFICIAL[0]]["IoU"])} on nominal layouts and '
        f'{fmt(official[FAST_WINDOW, OFFICIAL[2]]["IoU"])} under the official shift. '
        f'The balanced selection rule preferred {chosen["method"]}. In compensated virtual writes, '
        f'the Robust CNN reached mean IoU {fmt(virtual[ROBUST, "compensated"]["delivered_IoU"])} '
        'and had the highest p10 among the finalists.',
    ]
    family = {(row["method"], row["phase"], row["family"]): row for row in read(out / "family_breakdown.csv")}
    report_lines += [
        "", f'For dots under severe perturbations, the rate of zero IoU was '
        f'{fmt(100 * float(family[ROBUST, "severe", "dots"]["no_overlap_fraction"]), 1)}% for the Robust CNN and '
        f'{fmt(100 * float(family[HYBRID_WINDOW, "severe", "dots"]["no_overlap_fraction"]), 1)}% for the hybrid. '
        '[Results by family](family_breakdown.csv)',
    ]
    if (out / "dino_transfer" / "decision.json").is_file():
        transfer = read(out / "dino_transfer" / "ranking.csv")
        v3 = next(row for row in transfer if row["method"] == "DINOv3-S/16 224 + CNN")
        fast_v3 = next(row for row in transfer if row["method"] == "DINOv3-S/16 128 + CNN")
        control = next(row for row in transfer if row["method"] == "Random ViT-S/16 224 + CNN")
        choice = json.loads((out / "dino_transfer" / "decision.json").read_text(encoding="utf-8"))
        preferred = next(row for row in transfer if row["method"] == choice["preferred"])
        report_lines += [
            "", "## DINO transfer on 90 additional layouts", "",
            "The transfer trial used new masks and conditions, two seeds, and the same head architecture "
            "with frozen encoders. The random ViT-S/16 uses the 224-pixel resolution of the main DINOv3.",
            "", "| Method | Nominal IoU | Novel IoU | Stress IoU | Stress p10 | CPU ms | Utility |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in transfer:
            report_lines.append("| " + " | ".join((row["method"], *(fmt(row[k]) for k in
                                ("nominal", "novel", "stressed", "p10")), fmt(row["ms"], 1), fmt(row["utility"], 4))) + " |")
        report_lines += [
            "", f'DINOv3 at 224 pixels reached stressed p10 {fmt(v3["p10"])} and utility {fmt(v3["utility"], 4)}. '
            f'The random control reached utility {fmt(control["utility"], 4)}. At 128 pixels, latency fell '
            f'to {fmt(fast_v3["ms"], 1)} ms and novel-geometry IoU fell from {fmt(v3["novel"])} to {fmt(fast_v3["novel"])}. '
            f'The rule selected {preferred["method"]} with utility {fmt(preferred["utility"], 4)} '
            f'at {fmt(preferred["ms"], 1)} ms.',
            "", "[Paired intervals](dino_transfer/paired_intervals.csv) | [Official metrics](dino_transfer/official_summary.csv)",
        ]
    report_lines += [
        "", "## Limits", "",
        "The ranking depends on the decision weights. Confirmation uses distinct synthetic masks and held-out "
        "process conditions within the specified families and simulator. The intervals describe variability in "
        "these trials. The v2.0 demonstration uses a virtual instrument.",
        "", "[Reproduction commands](../../experiments/README.md)", "",
    ]
    path = out / "ASSESSMENT.md"
    path.write_text("\n".join(report_lines), encoding="utf-8")
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/overall_trial"))
    args = parser.parse_args()
    report(args.output)


if __name__ == "__main__":
    main()
