"""Serialize and normalize signed decimal weights without binary64 underflow."""

import mpmath as mp


def encode(value):
    if isinstance(value, mp.mpf):
        return mp.nstr(value, mp.mp.dps - 10)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def decimal_weight(value, error, log_scale, N, g, digits, relative):
    if N <= 0 or mp.mpf(g) <= 0:
        raise ValueError("Original positive N*g required")
    factor = mp.exp(mp.mpf(log_scale)) / (mp.mpf(N) * mp.mpf(g))
    w = mp.mpf(value) * factor
    e = mp.mpf(error) * factor
    text = mp.nstr(w, digits)
    render_error = abs(w - mp.mpf(text))
    e += render_error
    if not mp.isfinite(w) or not mp.isfinite(e) or e < 0 or (e > mp.mpf(str(relative)) * abs(w)):
        raise ArithmeticError("Authoritative decimal weight exceeds the original numerical budget")
    return dict(
        value=text,
        error=mp.nstr(e, digits),
        sign=int(mp.sign(w)),
        log_abs=mp.nstr(mp.log(abs(w)), digits) if w else None,
        serialization_error=mp.nstr(render_error, digits),
        N=N,
        proposal_density=g,
    )
