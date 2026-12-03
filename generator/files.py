"""JSON, event records, weights and run-file formats."""

import csv
import json
import mpmath as mp
import os
import tempfile
from pathlib import Path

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


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, default=encode, allow_nan=False) + "\n"
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))
