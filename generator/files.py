"""Read and write JSON files and tab-separated tables."""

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
    with Path(path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def kv(path):
    with Path(path).open() as stream:
        return dict(csv.reader(stream, delimiter="\t"))
