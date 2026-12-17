"""Load the pinned benchmark and v2.0 engine from the official checkout."""

import ast
import contextlib
from dataclasses import replace
import io
import json
import sys
from types import ModuleType

from matplotlib import pyplot as plt
import numpy as np

from .reference_inputs import COMMIT, NOTEBOOK, RESISTS, SHA256, WORKFLOWS, locate_checkout, verified_inputs

NOTEBOOK_SHA256 = SHA256[NOTEBOOK]
FAMILIES = ("lines", "dots", "rings")
TRAIN_CASES = tuple((family, seed) for family in FAMILIES for seed in range(96))
VALID_CASES = tuple((family, seed) for family in FAMILIES for seed in range(1000, 1012))
HELD_CASES = tuple((family, seed) for family in FAMILIES for seed in range(100, 104))
BOWTIES = tuple(("bowtie", seed) for seed in range(200, 208))
FRESH_CASES = tuple((family, seed) for family in FAMILIES for seed in range(700, 708))
FRESH_BOWTIES = tuple(("bowtie", seed) for seed in range(900, 908))


class Reference:
    def __init__(self, checkout=None):
        self.root = locate_checkout(checkout)
        self.inputs = verified_inputs(self.root)
        self.cells = {
            cell["id"]: "".join(cell["source"])
            for cell in json.loads(self.inputs[NOTEBOOK])["cells"] if cell["cell_type"] == "code"
        }
        self.scope = {"__name__": __name__}
        self._execute(("twin-02", "twin-03"))
        self.process = replace(self.scope["PRESETS"]["SEM", "PMMA/Si"], dx=2, dy=-1)
        self.nominal = self.model(self.process)
        self.size = self.scope["SIZE"]
        self.scope.update(process=self.process, twin=self.nominal)
        self.v2 = self._load_v2()

    def _execute(self, cell_ids):
        for key in cell_ids:
            exec(compile(self.cells[key], f"TwinLitho_Challenge.ipynb/{key}", "exec"), self.scope)

    def _load_v2(self):
        # The embedded source must match the v2 file in the checkout.
        tree = ast.parse(self.cells["v2-engine"])
        source = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(name, ast.Name) and name.id == "V2_SOURCE" for name in node.targets)
        )
        path = self.root / WORKFLOWS
        if self.inputs[WORKFLOWS] != source:
            raise ValueError(f"Official v2.0 engine mismatch. Use commit {COMMIT}.")
        name = "_twinlitho_pinned_v2"
        module = ModuleType(name)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        return module

    def model(self, process):
        return self.scope["TwinLitho"](process)

    def geometry(self, family, seed):
        return self.scope["geometry"](family, seed, self.size, self.process.pitch)

    def metrics(self, mask, target):
        return self.scope["metrics"](mask, target, self.process.pitch)

    def official_ml(self):
        """Reproduce the official regressor, including RNG draws before training."""
        process = self.process
        rng = np.random.default_rng(self.scope["SEED"])
        rng.normal(size=(2, self.size, self.size))  # parity test in twin-04
        radius = np.r_[0, np.geomspace(0.15, 44, 139)]
        rng.normal(0, 0.04, radius.size)  # PSF exercise in twin-06
        self.scope.update(rng=rng, process=process, twin=self.nominal)
        with contextlib.redirect_stdout(io.StringIO()):
            self._execute(("twin-10",))
        predict = self.scope["predict"]
        return lambda target: predict(target, self.nominal)

    def calibration(self):
        """Run published PMMA/HSQ exercises and return styled PMMA calibration chart."""
        self.scope.update(rng=np.random.default_rng(self.scope["SEED"]))
        output = io.StringIO()
        show = plt.show
        try:
            plt.show = lambda: None
            with contextlib.redirect_stdout(output):
                self._execute(("load-resists",))
                figure = plt.figure(figsize=(5.6, 3.2), layout="constrained")
                self._execute(("pmma-results", "hsq-results"))
        finally:
            plt.show = show
        # Harmonize styling with all other report figures while preserving exact upstream data.
        for ax in figure.axes:
            for line in ax.get_lines():
                line.set_color("#2b5d9a")
                line.set_linewidth(1.8)
            ax.set_axisbelow(True)
            ax.grid(alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
        if self.scope["RESIST_CSV"] != self.inputs[RESISTS]:
            raise ValueError(f"Official notebook and resist CSV differ. Use commit {COMMIT}.")
        names = ("centered_window_mass", "energy", "hsq_sigma", "hsq_threshold", "dot_prediction")
        values = {name: self.scope[name] for name in names}
        values.update(
            pmma_cold_warm_ratio=self.scope["cold"]["dose"] / self.scope["warm"]["dose"],
            hsq_measured_dot_nm=self.scope["dot"]["feature_nm"],
            hsq_bound_hit=bool(np.any(self.scope["fitted_hsq"].active_mask)),
            hsq_line_mismatch=float(np.exp(np.max(np.abs(self.scope["fitted_hsq"].fun)))),
        )
        return values, figure

    def shifted(self):
        """Read the public process only for scoring."""
        return self.model(replace(self.process, dx=4, dy=0, gain=0.87, core=1.35))
