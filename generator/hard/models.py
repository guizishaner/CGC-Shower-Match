"""Dipole models, coupling and projectile PDFs."""

import ctypes
import math
import os
from pathlib import Path

def width_parameters(parameters):
    """Express the width at fit_x0 in GeV squared, including archived input cards."""
    parameters = dict(parameters)
    if "profile_c" in parameters:
        historical = parameters.pop("profile_c")
        if "Q0_sq_GeV2" in parameters and parameters["Q0_sq_GeV2"] != historical:
            raise ValueError("Conflicting Q0_sq_GeV2 and historical profile_c")
        parameters["Q0_sq_GeV2"] = historical
    return parameters


def starting_x(parameters):
    """Read x_start; preserve an explicit historical evolution_x0 alias."""
    new = parameters.get("x_start")
    old = parameters.get("evolution_x0")
    if new is not None and old is not None and new != old:
        raise ValueError("Conflicting x_start and historical evolution_x0")
    value = new if new is not None else old
    if value is None or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("A finite x_start in (0,1) is required")
    return value


class MGBW:
    """Bessel K1 dipole with beta(x) = Q0^2 (x0/x)^lambda."""

    def __init__(self, target):
        self.parameters = width_parameters(target["gbw"])
        self.x_start = starting_x(self.parameters)

    def beta(self, x):
        p = self.parameters
        # Existing projected endpoint arithmetic can round the boundary upward.
        # Retain its original allowance; do not freeze or extrapolate the input.
        if not math.isfinite(x) or not 0 < x <= self.x_start * (1 + 1e-13):
            raise ValueError("Dipole x outside the declared small-x input domain")
        return p["Q0_sq_GeV2"] * (p["fit_x0"] / x) ** p["lambda"]

    def S_F(self, r, x):
        from scipy.special import k1

        if not math.isfinite(r) or r < 0:
            raise ValueError("Dipole radius must be finite and nonnegative")
        t = r * math.sqrt(self.beta(x))
        return float(t * k1(t)) if t else 1.0

    def N(self, r, x):
        if not math.isfinite(r) or r < 0:
            raise ValueError("Dipole radius must be finite and nonnegative")
        t = r * math.sqrt(self.beta(x))
        if t == 0:
            return 0.0
        if t < 1e-4:
            # Expansion of 1 - t K1(t) avoids loss of significance at the origin.
            logarithm = math.log(t) - math.log(2) + 0.5772156649015329
            return t * t * ((0.5 - logarithm) / 2 + t * t * (1.25 - logarithm) / 16)
        return 1.0 - self.S_F(r, x)

    def log_S(self, kT, x):
        if not math.isfinite(kT) or kT < 0:
            raise ValueError("Transverse momentum must be finite and nonnegative")
        beta = self.beta(x)
        return -math.log(math.pi * beta) - 2 * math.log1p(kT * kT / beta)

    def S(self, kT, x):
        if not math.isfinite(kT) or kT < 0:
            raise ValueError("Transverse momentum must be finite and nonnegative")
        beta = self.beta(x)
        return beta / (math.pi * (kT * kT + beta) ** 2)


def hard_dipole(target):
    if target["model"] != "MGBW":
        raise ValueError("The production hard provider requires the MGBW dipole")
    return MGBW(target)


def validate_coupling(c):
    if set(c) != {"provider", "alpha_mz", "order", "nfmax", "cmw", "alpha_max"} or c["provider"] != "pythia":
        raise ValueError("Explicit shared PYTHIA coupling configuration required")
    if (
        not 0 < c["alpha_mz"] < 1
        or c["order"] not in (1, 2, 3)
        or c["nfmax"] not in (5, 6)
        or c["cmw"] is not False
        or c["alpha_max"] != 0.7
    ):
        raise ValueError("Invalid shared MSbar coupling parameters")


class PythiaCoupling:
    def __init__(self, c):
        validate_coupling(c)
        filename = os.environ.get("GBW_COUPLING_LIBRARY")
        if not filename:
            raise RuntimeError("Set GBW_COUPLING_LIBRARY to the native coupling library")
        path = Path(filename).resolve()
        self.lib = ctypes.CDLL(str(path))
        self.lib.gbw_alpha_create_capped.argtypes = [
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
        ]
        self.lib.gbw_alpha_create_capped.restype = ctypes.c_void_p
        self.lib.gbw_alpha_destroy.argtypes = [ctypes.c_void_p]
        self.lib.gbw_alpha_evaluate.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.lib.gbw_alpha_evaluate.restype = ctypes.c_double
        self.lib.gbw_alpha_knots.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        self.lib.gbw_alpha_knots.restype = ctypes.c_int
        self.handle = self.lib.gbw_alpha_create_capped(
            c["alpha_mz"], c["order"], c["nfmax"], int(c["cmw"]), c["alpha_max"]
        )
        if not self.handle:
            raise RuntimeError("Native common coupling initialization failed")
        array = (ctypes.c_double * 16)()
        n = self.lib.gbw_alpha_knots(self.handle, array, 16)
        if n < 0:
            raise RuntimeError("Cannot read native coupling knots")
        self.knots = sorted(set(array[:n]))
        self.provenance = dict(
            **c,
            implementation="PYTHIA AlphaStrong",
            threshold_masses_GeV=[1.5, 4.8, 171.0],
            infrared="native AlphaStrong cap at 0.7",
            renorm_scale_multiplier=1.0,
            renorm_shift=0.0,
        )

    def __call__(self, q2):
        if not q2 > 0 or not math.isfinite(q2):
            raise ValueError("Positive finite coupling scale required")
        a = float(self.lib.gbw_alpha_evaluate(self.handle, q2))
        if not a > 0 or not math.isfinite(a):
            raise ArithmeticError("Invalid native coupling result")
        return a

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.gbw_alpha_destroy(self.handle)
            self.handle = None


def native_coupling(provider):
    return provider.alpha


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
