"""Project the finite MGBW four-point geometry over the full relative azimuth."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.special import j0, jv, k1

from .coordinate_cache import directory, save_npz
from .k1_accuracy import refined_rules
from .k1_four_point import four_point_rules, hankel_weights
from .k1_inclusive import adjoint, fundamental, panels, rule


def dimensionless_axis():
    return np.unique(np.concatenate([np.linspace(lo, hi, n + 1) for lo, hi, n in
                                     ((0, 3, 60), (3, 8, 60), (8, 16, 56), (16, 52, 128))]))


def transform_average(a, bs, mesh):
    """Apply Graf's addition identity to the outer Hankel transform."""
    cap = min(mesh.modes, math.ceil(a*mesh.r[-1] + 24))
    d = hankel_weights(mesh.d, a, cap, mesh.axis_d)
    left = np.einsum("md,mdr->mr", d, mesh.coefficients[:cap+1], optimize=True)
    modes = np.arange(cap+1)
    phase = (-1.)**modes
    phase[1:] *= 2
    lo, hi = mesh.r[:-1], mesh.r[1:]
    subdivisions = np.maximum(1, np.ceil((a+float(np.max(bs)))*(hi-lo)/math.pi).astype(int))
    indices = np.repeat(np.arange(len(lo)), subdivisions)
    subindex = np.arange(len(indices)) - np.repeat(np.cumsum(subdivisions)-subdivisions, subdivisions)
    step = (hi-lo)[indices]/subdivisions[indices]
    x, w = rule(9)
    r = (lo[indices,None] + step[:,None]*(subindex[:,None]+x)).ravel()
    measure = (step[:,None]*w).ravel()*r/(4*math.pi**2)
    averages = np.sum(jv(modes[:,None], a*r) * (left @ mesh.axis_r(r).T) * phase[:,None], axis=0)
    return j0(bs[:,None]*r) @ (measure*averages)


def companion_setup(bs, split, order):
    nmax = 42/split
    edges = [0., .0002, .002, .02, .1, .25, .5, .75, 1., 1.25, 1.5, *np.arange(2.,nmax,1.), nmax]
    n, w = panels(edges, order)
    th, tw = panels(np.pi*np.array([0., .002, .008, .025, .06, .13, .26, .5, .75, 1.]), order)
    avg = np.empty((len(bs), len(n)))
    tw /= np.pi
    sin2 = np.sin(th/2)**2
    for i in range(0, len(bs), 12):
        b = bs[i:i+12,None,None]
        actual = (b-n[None,:,None])**2 + 4*b*n[None,:,None]*sin2
        avg[i:i+12] = adjoint(actual) @ tw
    return n, 2*np.pi*w/n, split*n*k1(split*n), avg


def companion_average(a, bs, prepared):
    """Integrate the finite DPS companion with the reference mu/sqrt(beta)=1."""
    n, w, damping, avg = prepared
    fa = (1+a*a+n*n)/(np.pi*((1+(a-n)**2)*(1+(a+n)**2))**1.5)
    ref = fundamental(a*a)*adjoint(bs*bs)
    return (fa*damping*avg - ref[:,None]*(n < 1)) @ w


def setup(root):
    bs = dimensionless_axis()
    split = four_point_rules()[1].split_scale
    lo = companion_setup(bs, split, 16)
    hi = companion_setup(bs, split, 32)
    save_npz(root / "angular_companion.npz", axis=bs, **{
        tag+str(i): value for tag, parts in (("lo",lo), ("hi",hi)) for i,value in enumerate(parts)
    })


def worker(root, index, count):
    ladder = refined_rules()
    fine, tail = ladder.rules[3:]
    target = root / "angular_rows"
    target.mkdir(exist_ok=True)
    with np.load(root / "angular_companion.npz") as cache:
        bs = cache["axis"]
        lo = [cache["lo"+str(i)] for i in range(4)]
        hi = [cache["hi"+str(i)] for i in range(4)]
    for i in range(index, len(bs), count):
        dest = target / f"{i:03}.npz"
        if dest.exists():
            continue
        a = bs[i]
        c0 = transform_average(a, bs, fine)
        c1 = transform_average(a, bs, tail)
        d0, d1 = companion_average(a, bs, lo), companion_average(a, bs, hi)
        save_npz(dest, values=np.stack([c1+d1, 2*(abs(c1-c0)+abs(d1-d0))]))


def merge(root):
    axis = dimensionless_axis()
    data = []
    for i in range(len(axis)):
        with np.load(root / "angular_rows" / f"{i:03}.npz", allow_pickle=False) as row:
            data.append(row["values"])
    rows = np.stack(data, axis=1)
    if not np.isfinite(rows).all():
        raise ArithmeticError("A projected geometry entry is not finite")
    save_npz(root / "angular_geometry.npz", axis=axis, mean=rows[0], mesh_radius=rows[1])


@lru_cache(maxsize=2)
def load_path(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in ("axis", "mean", "mesh_radius")}


def load():
    path = directory() / "angular_geometry.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run build-kernels --part gluon.")
    return load_path(path)


def build(root, stage, shards, rank, workers):
    if stage in ("all", "prepare"):
        setup(root)
        save_npz(root / "angular_plan.npz", shards=shards)
    with np.load(root / "angular_plan.npz", allow_pickle=False) as plan:
        count = int(plan["shards"])
    if stage == "worker":
        if not 0 <= rank < count:
            raise ValueError("The gluon kernel worker rank is outside its plan")
        worker(root, rank, count)
    if stage == "all":
        if workers == 1:
            for i in range(count):
                worker(root, i, count)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(worker, [root] * count, range(count), [count] * count))
    if stage in ("all", "merge"):
        merge(root)
