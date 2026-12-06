"""Find a fixed, physically checked input that exercises PB boundary completion."""

import argparse
import csv
from decimal import Decimal as D
from decimal import localcontext
import json
from pathlib import Path
import shutil
import subprocess

from fixtures import ROOT
from generator.events.programs import FIELDS
from generator.files import table
from generator.events.programs import write_table
from generator.events.partons import budget_rows
from generator.events.partons import counts_of_colours
from generator.events.partons import row
from generator.events.partons import totals_gate
from generator.events.partons import total
from generator.config import configure
from fixtures import configuration
from native_checks import environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pythia", type=Path, required=True)
    parser.add_argument("--lhapdf", type=Path, required=True)
    parser.add_argument("--system", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "tests/build/native")
    parser.add_argument("--work", type=Path, default=ROOT / "tests/build/boundary_search")
    args = parser.parse_args()
    for key in ("pythia", "lhapdf", "system", "build"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    config = configuration()
    configure(config)
    inputs = ROOT / "tests/native_inputs"
    work = args.work.resolve()
    work.mkdir(exist_ok=False)
    original = table(inputs / "INPUT.tsv")
    records = []
    for energy in (40, 80, 20):
        for seed in range(1, 21):
            folder = work / f"energy{energy}_seed{seed}"
            folder.mkdir()
            hard = [row for row in original if row["origin"] == "hard"]
            with localcontext() as context:
                context.prec = 110
                e, x, y, z = total(hard)
                four = (D(5360) - e - energy, -x, -y, -z)
                mass = (four[0] ** 2 - sum(v * v for v in four[1:])).sqrt()
                hold = dict(row(3, "reserved_fake_momenta", 22, 0, 0, four, mass), recoil_group="fixed")
                frozen = hard + [hold]
                cols, acols = counts_of_colours(hard)
                ports = (next(iter(set(acols) - set(cols)), 0), next(iter(set(cols) - set(acols)), 0))
                budget = budget_rows(frozen, target_port=ports)
                # Nonzero beam masses give the boundary solver an interior apex.
                beam_energy = D(energy) / 2
                beam_mass = D("0.33")
                beam_z = (beam_energy ** 2 - beam_mass ** 2).sqrt()
                for j, beam in enumerate(budget):
                    beam.update(E=beam_energy, pz=beam_z if j == 0 else -beam_z,
                               px=D(0), py=D(0), m=beam_mass)
                rows = frozen + [dict(beam, recoil_group="budget") for beam in budget]
                closure, shell = totals_gate(rows)
                cols, acols = counts_of_colours(rows)
                assert cols == acols, "The complete native input must close all colour tags"
                write_table(folder / "INPUT.tsv", rows, FIELDS + ["recoil_group"])
            meta = (inputs / "META_54321.txt").read_text().split()
            meta[1] = str(seed)
            meta[2] = "0.01"
            meta[5] = meta[6] = str(2 * energy)
            (folder / "META.txt").write_text(" ".join(meta) + "\n")
            prefix = folder / "prefix"
            prefix.mkdir()
            command = [args.build / "bin/core/pb_recoil", folder / "INPUT.tsv", folder / "META.txt",
                       inputs / "parameters.tsv", prefix, "one"]
            with (folder / "prefix.log").open("w") as log:
                p = subprocess.run(list(map(str, command)), env=environment(args), stdout=log,
                                   stderr=subprocess.STDOUT, timeout=60)
            trace = prefix / "PB_trials.tsv"
            with trace.open() as stream:
                accepted = sum(row["decision"] == "ACCEPT" for row in csv.DictReader(stream, delimiter="\t"))
            record = dict(energy=energy, seed=seed, closure=closure, shell=shell,
                          recoil_returncode=p.returncode, accepted=accepted)
            records.append(record)
            if p.returncode == 0 and accepted:
                boundary = folder / "boundary"
                boundary.mkdir()
                command = [args.build / "bin/core/pb_boundary", folder / "INPUT.tsv", folder / "META.txt",
                           inputs / "parameters.tsv", boundary, "full", trace]
                with (folder / "boundary.log").open("w") as log:
                    p = subprocess.run(list(map(str, command)), env=environment(args), stdout=log,
                                       stderr=subprocess.STDOUT, timeout=60)
                record["boundary_returncode"] = p.returncode
                if p.returncode == 0:
                    destination = inputs / "boundary"
                    destination.mkdir(exist_ok=False)
                    for name in ("INPUT.tsv", "META.txt"):
                        shutil.copyfile(folder / name, destination / name)
                    shutil.copyfile(trace, destination / "PREFIX.tsv")
                    (destination / "checks.json").write_text(json.dumps(record, indent=2) + "\n")
                    (work / "results.json").write_text(json.dumps(records, indent=2) + "\n")
                    print("Boundary completion input found:", record, flush=True)
                    return
            print(record, flush=True)
    (work / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    raise RuntimeError("No successful boundary completion in the tested inputs")


if __name__ == "__main__":
    main()
