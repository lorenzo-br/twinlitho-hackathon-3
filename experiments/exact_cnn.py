"""Label-free CNN start for the exact planner, used by the fast hybrid method.

The network minimises the planner's own objective (window IoU plus the nominal margin barrier), so a
few solver steps finish the job. `FastPlanner` checks the certificate and falls back to the full
planner if the nominal pattern is not exact. Trained on lines, dots and rings only.
"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.exact_dose import BARRIER_MARGIN, ExactPlanner
from twinlitho_hackathon.engine import features
from twinlitho_hackathon.reference import FAMILIES, TRAIN_CASES, VALID_CASES, Reference
from twinlitho_hackathon.report import write_csv
from twinlitho_hackathon.window import WINDOW_VALIDATION_CASES

EXTRA_CASES = tuple((family, seed) for family in FAMILIES for seed in range(10000, 10600))
CHECKPOINT = Path("results/exact_cnn/model.pt")


def stages(steps):
    """Short continuation for the solver: sharpness, steps, rate."""
    return (10, steps // 4, .05), (20, steps // 4, .05), (40, steps // 2, .02)


class StartCNN(nn.Module):
    def __init__(self, cap, width=40, dilations=(1, 2, 4, 1, 2, 1)):
        super().__init__()
        self.cap = cap
        self.stem = nn.Conv2d(5, width, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d)
                                    for d in dilations)
        self.norms = nn.ModuleList(nn.GroupNorm(4, width) for _ in dilations)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        y = F.silu(self.stem(x))
        for block, norm in zip(self.blocks, self.norms, strict=True):
            y = y + F.silu(norm(block(y)))
        return self.cap * torch.sigmoid(x[:, -1] + self.head(y)[:, 0])


def objective(planner, dose, aligned, shifted, area, sharpness):
    exposure = planner.operator(dose)
    window = planner.window_iou(exposure[:, 1:], shifted, area, sharpness).mean((1, 2, 3))
    slack = planner._slack(exposure[:, 0], aligned)
    barrier = F.softplus(400 * (BARRIER_MARGIN - slack)).sum((-2, -1)) / 400
    return 1 - window + barrier, slack.amin((-2, -1))


def train(reference, epochs, device, seed=321, batch=16):
    torch.manual_seed(seed)
    planner = ExactPlanner(reference, device=device)

    def load(cases):
        targets = [reference.geometry(*case) for case in cases]
        parts = [planner._prepare(targets[i:i + 64]) for i in range(0, len(targets), 64)]
        aligned, shifted, area = (torch.cat([p[j] for p in parts]) if j != 1 else
                                  torch.cat([p[j].bool() for p in parts]) for j in range(3))
        x = torch.tensor(np.stack([features(reference, t) for t in targets]), device=device)
        return x, aligned, shifted, area

    data, valid = load((*TRAIN_CASES, *EXTRA_CASES)), load((*VALID_CASES, *WINDOW_VALIDATION_CASES))
    network = StartCNN(reference.process.cap).to(device)
    steps = epochs * (len(data[0]) // batch)
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps, pct_start=.1)
    best, done = np.inf, 0
    for epoch in range(1, epochs + 1):
        network.train()
        for index in torch.randperm(len(data[0]), device=device)[:steps // epochs * batch].split(batch):
            sharpness = 10 * 4**min(1., 1.25 * done / steps)
            x, aligned, shifted, area = (a[index] for a in data)
            loss = objective(planner, network(x), aligned, shifted.float(), area, sharpness)[0].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.)
            optimizer.step()
            schedule.step()
            done += 1
        network.eval()
        with torch.no_grad():
            scores = [objective(planner, network(x), a, s.float(), r, 40)
                      for x, a, s, r in zip(*(v.split(20) for v in valid), strict=True)]
        score = torch.cat([s[0] for s in scores]).mean().item()
        exact = int((torch.cat([s[1] for s in scores]) > 0).sum())
        if score < best:
            best = score
            CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in network.state_dict().items()}, CHECKPOINT)
        if epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch} validation objective {score:.4f} best {best:.4f} exact {exact}/60",
                  flush=True)


class FastPlanner:
    def __init__(self, planner, steps=40, checkpoint=CHECKPOINT):
        self.planner, self.stages = planner, stages(steps)
        self.network = StartCNN(planner.cap).to(planner.device).eval()
        self.network.load_state_dict(torch.load(checkpoint, map_location=planner.device,
                                                weights_only=True))
        self.fallbacks = 0

    def start(self, target):
        x = torch.tensor(features(self.planner.reference, target)[None], device=self.planner.device)
        with torch.no_grad():
            return self.network(x)

    def plan(self, target):
        dose = self.planner.plan([target], None, self.start(target), self.stages)
        for _ in range(3):  # a few extra steps are far cheaper than the fallback
            if self.certified(dose, target):
                return dose
            dose = self.planner.plan([target], None, dose, ((40, 40, .02),))
        if not self.certified(dose, target):
            self.fallbacks += 1
            dose = self.planner.plan([target])
        return dose

    def certified(self, dose, target):
        return self.planner.margin(dose.cpu().numpy().astype(float), [target])[0] > 0


def evaluate(reference, output):
    """Validation layouts only. Stress uses 64 draws that no planner or training run has seen."""
    from dataclasses import replace
    from scipy.stats import qmc
    from twinlitho_hackathon.window import WindowEvaluator

    torch.set_num_threads(1)
    p = reference.process
    processes = [p, *(replace(
        p, gain=.84 + .29 * a, core=p.core * (.9 + .42 * b), halo=p.halo * (.9 + .25 * c),
        fraction=p.fraction - .025 + .06 * d, dx=p.dx + int(5 * e) - 2, dy=p.dy + int(5 * f) - 2,
    ) for a, b, c, d, e, f in qmc.LatinHypercube(6, seed=777).random(64))]
    judge, planner = WindowEvaluator(reference, processes), ExactPlanner(reference)
    targets = [reference.geometry(*c) for c in (*VALID_CASES, *WINDOW_VALIDATION_CASES)]
    fast, rows = FastPlanner(planner), []
    options = {"CNN alone": fast.start}
    for k in (20, 40, 60, 80, 120):
        options[f"CNN + {k} steps"] = (
            lambda t, k=k: planner.plan([t], None, fast.start(t), stages(k)))
    options |= {"CNN + 40 steps, certified": fast.plan, "Full planner": lambda t: planner.plan([t])}
    for name, solve in options.items():
        solve(targets[0])
        doses, times = [], []
        for target in targets:
            begin = perf_counter()
            doses.append(solve(target)[0].cpu().numpy().astype(float))
            times.append(1e3 * (perf_counter() - begin))
        scores = np.stack([judge.score(d[None], t)[0] for d, t in zip(doses, targets, strict=True)])
        stress = scores[:, 1:]
        rows.append(dict(method=name, nominal=scores[:, 0].mean(),
                         exact=int((planner.margin(doses, targets) > 0).sum()), stress=stress.mean(),
                         p10=np.quantile(stress, .1), dose=np.mean(doses),
                         median_ms=np.median(times), max_ms=max(times)))
        print({k: round(float(v), 4) if not isinstance(v, str) else v for k, v in rows[-1].items()},
              flush=True)
    print("fallbacks to the full planner:", fast.fallbacks)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.command == "train":
        train(Reference(), args.epochs, args.device)
    else:
        evaluate(Reference(), CHECKPOINT.parent / "validation.csv")
