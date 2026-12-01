"""Evaluate the same native PYTHIA AlphaStrong implementation used by configured showers."""

from pathlib import Path
import ctypes, math, os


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
