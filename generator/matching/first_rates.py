"""First native I/FF rates with actual screening, PDF class and external vetoes.

Finite hard coefficients are not evaluated or changed here. Both rates are
conditional on the same native Born colour and recoil state used by the shower.
"""

import ctypes, functools, math, os
from ..runtime import settings, root_s
import numpy as np

PI = math.pi
CF = 4 / 3
TINY = 0.25e-6


def floor_F():
    return settings()["scales"]["Q_stop_F_GeV"] ** 2


def floor_I():
    return settings()["scales"]["Q_stop_I_GeV"] ** 2


def charm_mass():
    return settings()["native"]["shower_charm_mass_GeV"]


def bottom_mass():
    return settings()["native"]["shower_bottom_mass_GeV"]


class Native:
    def __init__(self, path, pdf_path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.first_configure.argtypes = [ctypes.c_char_p]
        self.lib.first_configure.restype = ctypes.c_int
        if self.lib.first_configure(os.environ["GBW_NATIVE_PARAMETERS"].encode()):
            raise RuntimeError("First-rate native configuration refused")
        p = ctypes.POINTER(ctypes.c_double)
        d = ctypes.c_double
        i = ctypes.c_int
        for name, args, ret in [
            ("first_alpha", [d], d),
            ("first_lambda3", [], d),
            ("first_freeze_scale2", [], d),
            ("first_threshold", [i], d),
            ("first_xf", [i, d, d], d),
            ("first_pdf_init", [ctypes.c_char_p], None),
            ("first_alpha_array", [i, p, p], None),
            ("first_xf_array", [i, i, p, d, p], None),
        ]:
            f = getattr(self.lib, name)
            f.argtypes = args
            f.restype = ret
        self.ptr = p
        self.lib.first_pdf_init(str(pdf_path).encode())
        self.lambda3 = self.lib.first_lambda3()
        self.freeze2 = self.lib.first_freeze_scale2()

    def alpha(self, t, ff=False):
        t = np.atleast_1d(t).astype("d")
        out = np.empty_like(t)
        self.lib.first_alpha_array(t.size, t.ctypes.data_as(self.ptr), out.ctypes.data_as(self.ptr))
        if ff:
            mask = t < 2.25
            out[mask] = np.minimum(out[mask], 2 * PI / (4.5 * np.log(t[mask] / self.lambda3**2)))
        return out

    def xf(self, id, x, t):
        x = np.atleast_1d(x).astype("d")
        out = np.empty_like(x)
        self.lib.first_xf_array(
            x.size, id, x.ctypes.data_as(self.ptr), float(t), out.ctypes.data_as(self.ptr)
        )
        return out

    def component(self, id, x, t, state):
        q = self.xf(id, x, t)
        if state == "valence":
            return np.maximum(0, q - self.xf(-id, x, t)) if id in [1, 2] else np.zeros_like(q)
        assert state == "sea"
        return np.maximum(0, self.xf(-id, x, t) if id in [1, 2] else q)


@functools.lru_cache(None)
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


def sinmap(a, b, n):
    x, w = nodes(n)
    theta = PI * (1 + x) / 4
    return a + (b - a) * np.sin(theta) ** 2, w * (b - a) * np.sin(2 * theta) * PI / 4


def guard(native, pdg, x, T, state, xmax):
    entry = T
    cut = floor_I()
    records = []
    z0 = x / xmax
    while entry > floor_I():
        lower = max(
            floor_I(),
            (
                bottom_mass() ** 2
                if entry > bottom_mass() ** 2
                else charm_mass() ** 2 if entry > charm_mass() ** 2 else floor_I()
            ),
        )
        zm = T / (T + lower)
        kernel = None
        if z0 < zm:
            if state == "valence":
                root = lambda z: (1 + math.sqrt(z)) / (1 - math.sqrt(z))
                kernel = 2 * CF * math.log(root(zm) / root(z0))
            else:
                den = max(1e-10, float(native.component(pdg, x, entry, state)[0]))
                g = max(0, float(native.xf(21, x, entry)[0]))
                kernel = (
                    2 * CF * 1.15 * math.log((1 - z0) / (1 - zm)) + 0.5 * 1.35 * (zm - z0) * g / den
                )
        records.append(dict(entry=entry, lower=lower, zmax=zm, kernel=kernel))
        if kernel is not None and kernel < 1e-6:
            cut = entry
            break
        if lower == floor_I():
            break
        entry = lower
    return dict(cutoff=cut, records=records)


def qT_fraction(t, z, T):
    u = z * t / ((1 - z) * T)
    ell = np.sqrt(np.maximum(0, t * (1 - u)))
    a = u * u * T + ell * ell
    b = 2 * u * math.sqrt(T) * ell
    lo = np.divide(floor_I() - a, b, out=np.full_like(b, -np.inf), where=b > 0)
    hi = np.divide(T - a, b, out=np.full_like(b, np.inf), where=b > 0)
    out = (np.arccos(np.clip(lo, -1, 1)) - np.arccos(np.clip(hi, -1, 1))) / PI
    out = np.where(b == 0, ((a >= floor_I()) & (a <= T)).astype(float), out)
    return np.maximum(0, out)


def angular_knots(t, T, zmin, zmax):
    K = math.sqrt(T)
    rt = math.sqrt(t)
    cuts = [zmin, zmax]
    for d in [-math.sqrt(floor_I()), math.sqrt(floor_I()), -K, K]:
        disc = t - 4 * K * (d - K)
        if disc < 0:
            continue
        for s in [-1, 1]:
            for sign in [-1, 1]:
                v = (s * rt + sign * math.sqrt(disc)) / (2 * K)
                if 0 < v < 1:
                    u = 1 - v * v
                    z = u * T / (t + u * T)
                    if zmin < z < zmax:
                        cuts.append(z)
    return sorted(set(cuts))


def integrate_I(
    native, born, meta, threshold, summary, lower=0, orders=(16, 32, 64, 128, 256, 512)
):
    T = born["cap"] ** 2
    x = born["xp"]
    pdg = born["pdg"]
    xmax = float(summary["native_xMax"])
    state = "valence" if int(meta["companion"]) == -3 else "sea"
    technical = guard(native, pdg, x, T, state, xmax)
    lo = max(floor_I(), lower, technical["cutoff"])
    remaining = root_s() - float(born["xA"]) * root_s()
    den = 1 - threshold / (root_s() * remaining)
    zmin = max(x / xmax, x / den) if den > 0 and remaining > 0 else 1.0
    if lo >= T or zmin >= 1:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    # zmax(t) > zmin is a quadratic support condition. Resolve its upper
    # endpoint before quadrature so a narrow lens is not hidden in zeros.
    limit = T * (1 - zmin) / zmin
    discriminant = limit * (limit - 4 * TINY)
    if discriminant <= 0:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    upper = min(T, math.nextafter((limit + math.sqrt(discriminant)) / 2, math.inf))
    if lo >= upper:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    if len(orders) < 2:
        raise ValueError("ISR rate integration needs at least two quadrature orders")
    p0 = float(summary["native_pT0Ref"])
    root = float(summary["native_rootS"])
    ref = float(summary["native_ecmRef"])
    power = float(summary["native_ecmPow"])
    p0 = (
        p0 * (root / ref) ** power
        if int(summary["native_pT0parametrization"]) == 0
        else p0 + power * math.log(root / ref)
    )
    knots = sorted(
        set(
            [lo, upper]
            + [
                v
                for v in [charm_mass() ** 2, bottom_mass() ** 2, 2.25 - p0 * p0, 23.04 - p0 * p0]
                if lo < v < upper
            ]
        )
    )
    values = []
    for n in orders:
        A = 0.0
        for left, right in zip(knots, knots[1:]):
            logt, wt = sinmap(math.log(left), math.log(right), n)
            tt = np.exp(logt)
            alpha = native.alpha(tt + p0 * p0)
            for t, w, al in zip(tt, wt, alpha):
                zmax = T * (t - TINY) / (t * t + T * (t - TINY))
                if zmax <= zmin:
                    continue
                denominator = max(1e-10, float(native.component(pdg, x, t, state)[0]))
                inner = 0.0
                cuts = angular_knots(t, T, zmin, zmax)
                for a, b in zip(cuts, cuts[1:]):
                    y, wy = sinmap(math.log(a / (1 - a)), math.log(b / (1 - b)), n)
                    z = 1 / (1 + np.exp(-y))
                    W = native.component(pdg, x / z, t, state) / denominator
                    raw = 0.5 * (1 + z * z) * W * (np.sqrt(z) if state == "valence" else 1 / 1.15)
                    proposal = (
                        2 / ((1 - z) * np.sqrt(z)) if state == "valence" else 2 * 1.15 / (1 - z)
                    )
                    inner += float(
                        np.dot(
                            wy, proposal * np.minimum(1, raw) * qT_fraction(t, z, T) * z * (1 - z)
                        )
                    )
                A += w * al / (2 * PI) * CF * t / (t + p0 * p0) * inner
        values.append(dict(order=n, A=float(A)))
        if len(values) > 1:
            err = abs(A - values[-2]["A"]) + abs(A) * 1e-10
            if err <= settings()["numerics"]["event_relative"] * abs(A):
                return dict(
                    status="PASS_NATIVE_I_RATE",
                    A=float(A),
                    error=float(err),
                    values=values,
                    guard=technical,
                    zmin=zmin,
                    pT0=p0,
                )
    return dict(
        status="REFUSED_NATIVE_I_CONVERGENCE",
        A=float(A),
        error=float(err),
        values=values,
        guard=technical,
        zmin=zmin,
        pT0=p0,
    )


def dipole(parent, recoiler):
    # Use longdouble for the boosted invariant and light-front basis.
    v = lambda r: np.array([r[k] for k in ["E", "px", "py", "pz"]], dtype=np.longdouble)
    p, r = v(parent), v(recoiler)
    if recoiler["origin"] == "target_fsr":
        # r has only a minus component. The dipole z and light-front z share
        # an axis, with z_native - 1/2 = beta * (z_lc - 1/2).
        s = float((p[0] + p[3]) * (r[0] - r[3]))
        return dict(s=s, mr=0., root=math.sqrt(s), gamma=1., corrected=s, Qd2=s)
    Q = p + r
    s = Q[0] ** 2 - np.dot(Q[1:], Q[1:])
    mr = np.longdouble(recoiler["m"])
    root = np.sqrt(s)
    E = (s - mr * mr) / (2 * root)
    u = Q / root
    n = (p - E * u) / E
    gamma = (n[0] + n[3]) / (u[0] + u[3])
    assert s > mr * mr and abs(gamma) < 1
    return dict(
        s=float(s),
        mr=float(mr),
        root=float(root),
        gamma=float(gamma),
        corrected=float((root - mr) ** 2),
        Qd2=float((s - mr * mr) ** 2 / s),
    )


def ff_bulk(native, d, C, lo, n):
    T = min(C, d["corrected"] / 4)
    knots = sorted(
        set([lo, T] + [v for v in [native.freeze2, math.e * native.lambda3**2, 2.25, 23.04] if lo < v < T])
    )
    A = 0.0
    for left, right in zip(knots, knots[1:]):
        logt, w = sinmap(math.log(left), math.log(right), n)
        t = np.exp(logt)
        c = (np.sqrt(t * d["s"]) - t) / (d["s"] - d["mr"] ** 2)
        assert np.all((c > 0) & (c <= 0.25 + 1e-12))
        eta = 2 * c / (1 + np.sqrt(np.maximum(0, 1 - 4 * c)))
        integral = 2 * np.log((1 - eta) / eta) - 1.5 + 3 * eta
        A += np.dot(w, native.alpha(t, True) * CF / (2 * PI) * integral)
    return float(A)


def ff_lens(native, d, C, lo, n):
    s = d["s"]
    m2 = d["mr"] ** 2
    gamma = d["gamma"]
    if m2 == 0 and gamma == 1:
        # w*z_lc*(1-z_lc) <= w*z_native*(1-z_native) throughout this dipole.
        return 0.0
    wmin = 4 * C
    wnative = math.sqrt(C) * (s - m2) / (math.sqrt(s) - math.sqrt(C)) if s > C else d["corrected"]
    wmax = min(wnative, d["corrected"])
    if wmax <= wmin or lo >= C:
        return 0.0
    if gamma >= 0:
        # End the quadrature at the actual LC-veto support. Integrating the
        # long zero interval can make two low orders miss the whole lens.
        g2 = gamma * gamma
        D = s - m2
        a = s - C * (1 - g2)
        b = 2 * C * (1 - g2) * D + 4 * C * g2 * s
        c = C * (1 - g2) * D * D
        support = (b + math.sqrt(b * b + 4 * a * c)) / (2 * a)
        wmax = min(wmax, support)
        if wmax <= wmin:
            return 0.0
    logw, ww = sinmap(math.log(wmin), math.log(wmax), n)
    total = 0.0
    for w, wx in zip(np.exp(logw), ww):
        beta2 = 1 - 4 * w * s / (s + w - m2) ** 2
        if beta2 <= 0:
            continue
        beta = math.sqrt(beta2)
        edge = math.sqrt(max(0, 1 - 4 * C / w))
        A = (beta + gamma) / (1 + beta * gamma)
        B = math.sqrt(max(0, (1 - beta2) * (1 - gamma * gamma))) / (1 + beta * gamma)
        left = edge / beta
        right = 1.0 if abs(A) <= edge else abs(A) * edge + B * math.sqrt(1 - edge * edge)
        right = min(right, math.sqrt(max(0, 1 - 4 * lo / w)) / beta)
        if right <= left:
            continue
        cuts = sorted(
            set(
                [left, right]
                + [
                    v
                    for v in [
                        a * A * edge + b * B * math.sqrt(1 - edge * edge)
                        for a in [-1, 1]
                        for b in [-1, 1]
                    ]
                    if left < v < right
                ]
            )
        )
        inner = 0.0
        for a, b in zip(cuts, cuts[1:]):
            c, wc = sinmap(a, b, n)
            z = (1 + beta * c) / 2
            t = w * z * (1 - z)
            mean = A * c
            amp = B * np.sqrt(np.maximum(0, 1 - c * c))

            def cdf(e):
                q = np.divide(e - mean, amp, out=np.zeros_like(amp), where=amp > 0)
                return np.where(
                    amp > 0, 1 - np.arccos(np.clip(q, -1, 1)) / PI, (mean <= e).astype(float)
                )

            fraction = cdf(edge) - cdf(-edge)
            weight = beta / 2 * (8 / (1 - beta * beta * c * c) - 3)
            inner += np.dot(wc, weight * fraction * native.alpha(t, True))
        total += wx * inner * CF / (2 * PI)
    return float(total)


def integrate_F(native, parent, recoiler, cap, lower=0, orders=(16, 32, 64, 128, 256, 512)):
    d = dipole(parent, recoiler)
    C = cap * cap
    lo = max(floor_F(), lower)
    T = min(C, d["corrected"] / 4)
    if lo >= T:
        return dict(status="PASS_EMPTY_NATIVE_F", A=0.0, error=0.0, values=[], domain=d)
    if len(orders) < 3:
        raise ValueError("FSR rate integration needs at least three quadrature orders")
    values = []
    err = float("inf")
    for n in orders:
        bulk = ff_bulk(native, d, C, lo, n)
        lens = ff_lens(native, d, C, lo, n)
        A = bulk - lens
        assert A >= 0 and lens >= 0
        values.append(dict(order=n, A=A, bulk=bulk, lens=lens))
        if len(values) > 2:
            prev = values[-2]
            older = values[-3]
            recent = abs(bulk - prev["bulk"]) + abs(lens - prev["lens"])
            previous = abs(prev["bulk"] - older["bulk"]) + abs(prev["lens"] - older["lens"])
            err = 4 * max(recent, previous) + abs(A) * 1e-10
            if err <= settings()["numerics"]["event_relative"] * abs(A):
                return dict(status="PASS_NATIVE_F_RATE", A=A, error=err, values=values, domain=d)
    return dict(status="REFUSED_NATIVE_F_CONVERGENCE", A=A, error=err, values=values, domain=d)
