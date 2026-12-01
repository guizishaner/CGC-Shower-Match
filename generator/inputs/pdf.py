"""Native signed LHAPDF density and the explicitly configured shared PYTHIA coupling."""

from pathlib import Path
import math


class NativePDF:
    def __init__(self, config, pdg):
        import lhapdf

        self.pdg = pdg
        self.config = config
        info = config["inputs"]
        lhapdf.setVerbosity(0)
        lhapdf.setPaths([info["pdf_data_path"]])
        self.member = lhapdf.mkPDF(info["pdf_set"], info["pdf_member"])
        if callable(getattr(self.member, "setForcePositive", None)):
            self.member.setForcePositive(0)
        else:
            # Native Python bindings expose member metadata before the first
            # xfx query, when LHAPDF caches this flag. Grid files stay unchanged.
            metadata = self.member.info()
            metadata.set_entry("ForcePositive", "0")
            if int(metadata.get_entry("ForcePositive")) != 0:
                raise RuntimeError("Cannot configure the raw signed hard PDF")
        base = Path(info["pdf_data_path"]) / info["pdf_set"]
        grid = base / (info["pdf_set"] + "_" + str(info["pdf_member"]).zfill(4) + ".dat")
        self.provenance = dict(
            set=info["pdf_set"],
            member=info["pdf_member"],
            quark_pdg=pdg,
            native_version=lhapdf.version(),
            hard_force_positive=0,
            grid_file=grid.name,
        )
        xx = set()
        tt = set()
        lines = grid.read_text().splitlines()
        for i, line in enumerate(lines[:-2]):
            if line.strip() == "---":
                try:
                    xx.update(map(float, lines[i + 1].split()))
                    tt.update(q * q for q in map(float, lines[i + 2].split()))
                except ValueError:
                    pass
        if not xx or not tt:
            raise RuntimeError("Missing native PDF integration knots")
        from .coupling import PythiaCoupling

        self.coupling = PythiaCoupling(config["inputs"]["alpha_s"])
        self.provenance["coupling"] = self.coupling.provenance
        self.xknots = sorted(xx)
        self.tknots = sorted(tt | set(self.coupling.knots))

    def quark(self, x, q2):
        if not 0 < x < 1:
            return 0.0
        v = self.member.xfxQ2(self.pdg, x, q2) / x
        if not math.isfinite(v):
            raise ArithmeticError("Nonfinite signed native PDF")
        return v

    def alpha(self, q2):
        v = self.coupling(q2)
        if not v > 0 or not math.isfinite(v):
            raise ArithmeticError("Invalid native alpha_s")
        return v
