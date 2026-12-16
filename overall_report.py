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

from overall_protocol import CONFIRM_SEED, SEEDS
from overall_trial import ranking_rows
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
    return f"{float(value):.{n}f}".replace(".", ",")


def delta(value, n=5):
    return f"{float(value):+.{n}f}".replace(".", ",").replace("-", "−")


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
            linestyle="--", lw=1.4, color="#50746e", label="Fronteira qualidade × latência")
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
    ax.set_xlabel("Latência por layout em CPU, ms (escala logarítmica)")
    ax.set_ylabel("Qualidade agregada antes da penalização temporal")
    ax.set_title("Fidelidade e latência no TwinLitho", loc="left", weight="bold", color="#163538")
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
    report_lines = ["# TwinLitho 3.21 — decisão geral", "",
                    f'**{chosen["method"]} oferece o equilíbrio escolhido pelo protocolo.** '
                    f'O método obteve utilidade {fmt(chosen["utility"],4)}, qualidade {fmt(chosen["quality"],4)} '
                    f'e latência mediana ponderada de {fmt(chosen["ms"],1)} ms por layout em uma thread.', ""]
    if chosen["method"] != top["method"]:
        report_lines.append(f'O maior valor de utilidade foi {fmt(top["utility"],4)} com {top["method"]}. '
                            'A regra de proximidade de desempenho favoreceu a opção mais rápida.')
        report_lines.append("")
    report_lines += [f'Foram triados {len(frozen["screened"])} métodos, dos quais {len(rows)} passaram à confirmação '
                    'independente. A confirmação usou 80 layouts com 32 perturbações e 40 layouts com 20 perturbações '
                    'mais severas. As duas sementes primárias foram medidas nas duas partições. Os pesos, '
                    'as tolerâncias e o desempate estão no protocolo. [Protocolo](../../OVERALL_PROTOCOL.md)', "",
                    "## Ranking confirmado", "",
                    "| Método | IoU nominal | IoU inédito | IoU estresse | p10 estresse | PSF alternativa | CPU ms | Utilidade |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        report_lines.append("| " + " | ".join((row["method"], *(fmt(row[k]) for k in
                             ("nominal", "novel", "stressed", "p10", "alternate_psf")),
                             fmt(row["ms"],1), fmt(row["utility"],4))) + " |")
    report_lines.extend(["", "[Fronteira qualidade × latência](pareto.png) · [Ranking completo](ranking.csv) · [Resultados por família](family_breakdown.csv)",
                         "", "## Comparações pareadas e sensibilidade", ""])
    for baseline in dict.fromkeys((HYBRID_WINDOW, ROBUST, decision["nearest"])):
        if chosen["method"] == baseline:
            continue
        interval = intervals[chosen["method"], baseline, "utility"]
        diff = float(chosen["utility"]) - float(lookup[baseline]["utility"])
        report_lines.append(f'- Frente a `{baseline}`, a diferença de utilidade foi **{delta(diff)}**, '
                            f'com IC pareado de 95% de {delta(interval["ci_low"])} a {delta(interval["ci_high"])}.')
    report_lines.append("- Nas 16 combinações de pesos e custo por duplicação de latência, a regra escolheu " + ", ".join(
        f"{name} em {count}" for name, count in sensitivity.most_common()) + ".")
    third = [(r["method"], fmt(r["utility"],4)) for r in as_third]
    report_lines += ["- Na terceira semente, a utilidade foi " + ", ".join(f"{name} {score}" for name, score in third) + ".",
                     "", "[Intervalos pareados](paired_intervals.csv) · [Pesos e custo alternativos](ranking_sensitivity.csv) · [Terceira semente](third_seed_ranking.csv)",
                     "", "## Splits oficiais e execução virtual", "",
                     "| Método | Layouts inéditos | Bowties | Shift oficial | IoU virtual compensado | p10 virtual |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in decision["finalists"]:
        virt = virtual[name, "compensated"]
        report_lines.append("| " + " | ".join((name, *(fmt(official[name, split]["IoU"]) for split in OFFICIAL),
                                                fmt(virt["delivered_IoU"]), fmt(virt["p10_delivered_IoU"]))) + " |")
    virtual_low, virtual_high = virtual_interval(out, ROBUST, HYBRID_WINDOW)
    report_lines += ["", f'Foram simuladas {virtual[chosen["method"], "compensated"]["n"]} execuções compensadas por método '
                     'com as mesmas trajetórias físicas de deriva em cada par. A latência de inferência é medida antes '
                     'da execução virtual, cujo arquivo registra as restrições de dwell e quantização. '
                     'A diferença de IoU virtual entre Robust CNN e o híbrido teve IC pareado de 95% de '
                     f'{delta(virtual_low,3)} a {delta(virtual_high,3)} ao reamostrar os 12 layouts dentro das famílias.',
                     "", "[CSV oficial da rodada](benchmark.csv) · [Métricas oficiais detalhadas](official_summary.csv) · [Execuções virtuais](virtual_pairs.csv) · [Receitas de demonstração](recipes)"]
    report_lines += ["", "## Decisão para a entrega", "",
                     f'O `Hybrid + window` lidera a fidelidade nominal, com IoU {fmt(official[HYBRID_WINDOW, OFFICIAL[0]]["IoU"])} '
                     f'nos layouts oficiais e {fmt(official[HYBRID_WINDOW, OFFICIAL[1]]["IoU"])} nos bowties. '
                     'A extensão virtual complementa o teste de dose inversa, que o enunciado mantém '
                     'como protocolo primário. Isso favorece manter o híbrido para a entrega e relatar o custo '
                     'em CPU e a sensibilidade sob deriva. '
                     '[Enunciado do desafio](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)',
                     "", f'Para um orçamento de latência menor com fidelidade nominal ainda prioritária, `Window search` '
                     f'atingiu {fmt(official[FAST_WINDOW, OFFICIAL[0]]["IoU"])} no nominal e '
                     f'{fmt(official[FAST_WINDOW, OFFICIAL[2]]["IoU"])} no shift oficial. '
                     f'Com os pesos equilibrados, `{chosen["method"]}` entrega a opção rápida. '
                     f'Na execução virtual compensada, a `Robust CNN` atingiu IoU {fmt(virtual[ROBUST, "compensated"]["delivered_IoU"])} '
                     'e teve o maior percentil 10 entre os finalistas avaliados.']
    family = {(r["method"], r["phase"], r["family"]): r for r in read(out / "family_breakdown.csv")}
    report_lines += ["", f'Em pontos sob perturbações severas, a frequência de IoU zero foi '
                     f'{fmt(100 * float(family[ROBUST, "severe", "dots"]["no_overlap_fraction"]),1)}% com a `Robust CNN` '
                     f'e {fmt(100 * float(family[HYBRID_WINDOW, "severe", "dots"]["no_overlap_fraction"]),1)}% com o híbrido. '
                     'Esse recorte explica parte da vantagem de robustez observada no teste. [Resultados por família](family_breakdown.csv)']
    if (out / "dino_transfer" / "decision.json").is_file():
        transfer = read(out / "dino_transfer" / "ranking.csv")
        v3 = next(row for row in transfer if row["method"] == "DINOv3-S/16 224 + CNN")
        fast_v3 = next(row for row in transfer if row["method"] == "DINOv3-S/16 128 + CNN")
        control = next(row for row in transfer if row["method"] == "Random ViT-S/16 224 + CNN")
        choice = json.loads((out / "dino_transfer" / "decision.json").read_text(encoding="utf-8"))
        preferred = next(row for row in transfer if row["method"] == choice["preferred"])
        report_lines += ["", "## Transferência DINO com 90 layouts adicionais", "",
                         "O ensaio adicional usou máscaras e condições de processo novas, duas sementes e o mesmo cabeçote convolucional para cada variante ViT. Os backbones ficaram congelados. O controle aleatório ViT-S/16 usa a mesma resolução de 224 pixels do DINOv3 principal. A versão de 128 pixels mede a troca entre velocidade e precisão.",
                         "", "| Método | IoU nominal | IoU inédito | IoU estresse | p10 estresse | CPU ms | Utilidade |",
                         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in transfer:
            report_lines.append("| " + " | ".join((row["method"], *(fmt(row[k]) for k in
                                ("nominal", "novel", "stressed", "p10")), fmt(row["ms"],1), fmt(row["utility"],4))) + " |")
        report_lines += ["", f'O DINOv3 de 224 pixels atingiu p10 de {fmt(v3["p10"])} sob estresse. '
                         f'O controle aleatório obteve utilidade {fmt(control["utility"],4)} e o backbone pré-treinado, '
                         f'{fmt(v3["utility"],4)}. Reduzir a resolução para 128 pixels diminuiu a latência para '
                         f'{fmt(fast_v3["ms"],1)} ms e reduziu o IoU nas geometrias inéditas de {fmt(v3["novel"])} '
                         f'para {fmt(fast_v3["novel"])}. A regra voltou a escolher `{preferred["method"]}`, com '
                         f'utilidade {fmt(preferred["utility"],4)} em {fmt(preferred["ms"],1)} ms.',
                         "", "[Comparações pareadas](dino_transfer/paired_intervals.csv) · [Scores oficiais](dino_transfer/official_summary.csv) · [Checkpoint DINOv3](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)"]
    report_lines += ["", "## Limites", "", "Os dados são sintéticos e a posição no ranking depende dos pesos de decisão. A etapa de confirmação usa máscaras distintas e processos não usados no treino, dentro das famílias e do simulador especificados. Os intervalos descrevem variabilidade entre layouts e condições nesses testes. O ensaio v2.0 usa um instrumento virtual.",
                     "", "## Reprodução", "", "Os checkpoints ampliados e a referência da terceira semente ficam em `models/`. O terceiro checkpoint da Multiscale CNN fica em `results/attention_trial/1321/`. Use o checkout upstream fixado e os comandos abaixo a partir da pasta `TwinLitho_Hackathon`.", "", "```powershell",
                     "python overall_trial.py confirm --seed 321", "python overall_trial.py confirm --seed 821",
                     "python overall_trial.py rank", "python overall_trial.py prepare-third",
                     "python overall_trial.py confirm --seed 1321", "python overall_trial.py official",
                     "python overall_virtual.py", "python overall_report.py", "```", ""]
    (out / "AVALIACAO.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(out / "AVALIACAO.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/overall_trial"))
    args = parser.parse_args()
    report(args.output)


if __name__ == "__main__":
    main()
