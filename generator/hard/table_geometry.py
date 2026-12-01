"""Physical angular factors for interpolating the locally subtracted real coefficient."""

import math


H_FIELDS = ("regular", "pole", "linear", "difference")
S_FIELDS = ("Born", "Nq", "Ng")
H_AXES = ("p1T_GeV", "p2T_GeV", "z", "delta_phi_rad", "XH", "xp")
S_AXES = ("pBT_GeV", "x", "XB")
H_GEOMETRY_AXES = ("p1T_GeV", "p2T_GeV", "delta_phi_rad", "XH")
H_GEOMETRY_DTYPE = [("W4", "<f8"), ("W4_error", "<f8")]
H_CELL_DTYPE = [("residual", "<f8"), ("center_error", "<f8")]
H_REPRESENTATION = "mgbw_W4_geometry_v1"
H_INELASTIC_FIELD = "W4_finite_inelastic"
H_INELASTIC_DTYPE = [(H_INELASTIC_FIELD, "<f8"), ("W4_error", "<f8")]
H_INELASTIC_REPRESENTATION = "w4_finite_inelastic_v1"
TABLE_FORMAT_VERSION = 4
SUPPORTED_TABLE_VERSIONS = (1, 2, 3, TABLE_FORMAT_VERSION)
TABLE_STEMS = {"S": "single_inclusive_coefficients", "H": "w4_finite_inelastic"}


def table_filename(kind, version=TABLE_FORMAT_VERSION, *, cells=False):
    """Resolve the array filename for a supported table bundle version."""
    if kind not in TABLE_STEMS:
        raise ValueError(f"Unknown hard table kind: {kind}")
    if version not in SUPPORTED_TABLE_VERSIONS:
        raise ValueError(f"Unsupported hard table version: {version}")
    stem = TABLE_STEMS[kind] if version == TABLE_FORMAT_VERSION else kind
    suffix = "_cells" if cells else ""
    return f"{stem}{suffix}.npy"


def pair_multipliers(p1, p2, z, phi, cutoff):
    """Multiply smooth table fields by the exact local subtraction at the queried point."""
    # Choose the quark along x. This form retains small relative momenta near phi = 0.
    a, b = (1.0 - z) * p1, z * p2
    sin_phi = 0.0 if phi == math.pi else math.sin(phi)
    rel_x = (a - b) + 2.0 * b * math.sin(0.5 * phi) ** 2
    rel_y = -b * sin_phi
    rel2 = rel_x * rel_x + rel_y * rel_y
    if rel2 == 0 or (phi == 0 and z == p1 / (p1 + p2)):
        raise ValueError("The exactly collinear H coefficient has no pointwise value")
    p_dot_rel = p1 * rel_x
    if rel2 >= cutoff * cutoff:
        return 1.0, 1.0 / rel2, p_dot_rel / rel2, 0.0
    kx = (p1 - p2) + 2.0 * p2 * math.cos(0.5 * phi) ** 2
    k_dot_rel = kx * rel_x + p2 * sin_phi * rel_y
    delta = 2.0 * k_dot_rel / z + rel2 / (z * z)
    return 1.0, 0.0, p_dot_rel / rel2, delta / rel2
