"""Create fixed PB inputs once from the unchanged event construction code."""

from decimal import localcontext
import json
from pathlib import Path

import mpmath as mp

from fixtures import ROOT
from fixtures import configuration
from generator.config import configure
from generator.hard.physical_fraction import RealPoint
from generator.events.programs import FIELDS
from generator.events.programs import table
from generator.events.partons import begin
from generator.events.partons import budget_rows
from generator.events.partons import close_beam
from generator.events.partons import counts_of_colours
from generator.events.partons import row
from generator.events.partons import totals_gate
from generator.programs import parameters
from generator.events.partons import total
from generator.events.partons import prepared_H


def main():
    directory = ROOT / "tests" / "native_inputs"
    directory.mkdir(exist_ok=False)
    config = configuration()
    configure(config)
    (directory / "parameters.tsv").write_text(parameters(config))
    # Two forward massless hard partons with a nonzero total transverse momentum.
    prepared, _ = prepared_H(RealPoint(mp.mpf("0.05"), mp.mpf("0.04"), (3, 0), (-2, 0)), 2, -3)
    hard = prepared["real"]
    active, meta = begin(hard, 2)
    with localcontext() as context:
        context.prec = 110
        reserved = active[len(hard):] + close_beam(active, meta)
        e, x, y, z = total(reserved)
        hold = row(3, "reserved_fake_momenta", 22, 0, 0, (e, x, y, z),
                              (e * e - x * x - y * y - z * z).sqrt())
        frozen = [dict(row, recoil_group="hard_descendants") for row in hard]
        frozen.append(dict(hold, recoil_group="fixed"))
        cols, acols = counts_of_colours(hard)
        ports = (next(iter(set(acols) - set(cols)), 0), next(iter(set(cols) - set(acols)), 0))
        rows = frozen + [dict(row, recoil_group="budget")
                         for row in budget_rows(frozen, target_port=ports)]
        closure, shell = totals_gate(rows)
        table(directory / "INPUT.tsv", rows, FIELDS + ["recoil_group"])
    cap = prepared["meta"]["cap"]
    for seed in (12345, 54321):
        values = ("case", seed, prepared["xA"], *prepared["K"], cap, cap,
                  prepared["meta"]["target_col"], prepared["meta"]["target_acol"])
        (directory / f"META_{seed}.txt").write_text(" ".join(map(str, values)) + "\n")
    (directory / "checks.json").write_text(json.dumps({
        "closure": closure, "shell": shell, "criterion": "both <= 1e-12",
        "description": "Synthetic massless two-parton event; constructed before production cleanup",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
