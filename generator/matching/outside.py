"""Integrate and shower the pure MC counterterm on the complement of the H window."""

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mpmath as mp
import numpy as np
from scipy.special import expit, logit, ndtr, ndtri
from scipy.stats import qmc

from generator import pipeline
from generator.analysis.ledger import fields, vector as observables
from generator.config import counterterm_response_index
from generator.hard.lookup import HardTables
from generator.io import requests
from generator.io.events import read, save
from generator.matching import real_counter as counter
from generator.matching.real_kinematics import LD


REGIONS = ("low_g", "low_q", "high_g", "high_q")


def pair_proposal(cube, region, config):
    """Draw in K_T, pair plus momentum, one daughter p_T, and its plus fraction.

    The selected daughter and its transverse vector define both real partons.
    The density is in dy_q d2p_q dy_g d2p_g, including the global azimuth.
    """
    a, b, c, d, e, f, h = cube.T
    beam = config["collision"]["sqrt_s_GeV"]
    x0 = config["target"]["gbw"]["x_start"]
    born_low, born_high = config["sampling"]["hard_pt_GeV"]
    lo, hi = config["sampling"].get("h_pt_GeV", (born_low, born_high))
    shape = config["sampling"]["born"]
    log_span = math.log(born_high / born_low)
    kt = born_low * np.exp(log_span * a)
    ylow, yhigh = np.log(kt / (beam*x0)), np.log(beam/kt)
    mean, width = shape["rapidity_mean"], shape["rapidity_width"]
    flat = shape["rapidity_uniform_fraction"]
    al, ah = ndtr((ylow-mean)/width), ndtr((yhigh-mean)/width)
    y = np.where(b < flat, ylow + (yhigh-ylow)*b/flat,
                 mean + width*ndtri(al + (ah-al)*(b-flat)/(1-flat)))
    y_pdf = flat/(yhigh-ylow) + (1-flat)*np.exp(-0.5*((y-mean)/width)**2)/(math.sqrt(math.tau)*width*(ah-al))
    pp = kt * np.exp(y)
    phi, psi = math.tau*c, math.tau*d
    m2 = x0 * beam * pp
    m = np.sqrt(m2)
    radius_max = (m2-kt*kt)/(2*(m-kt*np.cos(psi)))
    start = 0.0 if region.startswith("low") else hi
    end = np.minimum(lo, radius_max) if start == 0.0 else radius_max
    valid = end > start
    end = np.where(valid, end, start + 1.)
    if start == 0:
        pt = e * end
        radial_pdf = 1/end
    else:
        # Resolve the populated edge near 30 GeV with a nonzero broad tail.
        length = np.log1p((end-start)/2)
        pt = start + 2*np.expm1(e*length)
        radial_pdf = 1/(length*(pt-start+2))
    kx, ky = kt*np.cos(phi), kt*np.sin(phi)
    px, py = pt*np.cos(phi+psi), pt*np.sin(phi+psi)
    rx, ry = kx-px, ky-py
    other = np.hypot(rx, ry)
    disc = (m2-(pt+other)**2)*(m2-(pt-other)**2)
    valid &= disc > 0
    radius = np.sqrt(np.maximum(0., disc))
    high = (m2+pt**2-other**2+radius)/(2*m2)
    low = pt**2/(m2*np.maximum(high, 1e-100))
    valid &= (low > 0) & (low < high) & (high < 1)
    low, high = np.where(valid, low, .001), np.where(valid, high, .999)
    log_l, log_h = logit(low), logit(high)
    v = np.where(h < .8, expit(log_l + (log_h-log_l)*f), low + (high-low)*f)
    fraction_pdf = .8/((log_h-log_l)*v*(1-v)) + .2/(high-low)
    density = y_pdf*radial_pdf*fraction_pdf*v*(1-v)/(math.tau**2*log_span*kt**2*pt)
    x = pp/beam
    qp, gp = (np.stack((rx, ry), axis=-1), np.stack((px, py), axis=-1))
    xq, xg = (x*(1-v), x*v)
    if region.endswith("_q"):
        qp, gp, xq, xg = gp, qp, xg, xq
    p, q = np.linalg.norm(qp, axis=1), np.linalg.norm(gp, axis=1)
    # Disjoint ownership at the intersections of the excluded strips.
    if region == "low_q":
        valid &= q >= lo
    elif region == "high_g":
        valid &= p >= lo
    elif region == "high_q":
        valid &= (q >= lo) & (q <= hi)
    xh = (p*p/xq + q*q/xg)/(beam*beam)
    return qp, gp, xq, xg, p, q, xh, density, valid


def vector(pt, x, beam):
    pt = np.asarray(pt, dtype=LD)
    plus = LD(x)*beam
    minus = np.dot(pt,pt)/plus
    return np.array([(plus+minus)/2, *pt, (plus-minus)/2], dtype=LD)


def replicate(run, index):
    """Produce one unbiased signed histogram from a scrambled real-phase-space net."""
    _, cfg = pipeline.open_run(run)
    pipeline.activate(run, cfg)
    mp.mp.dps = cfg["numerics"]["working_digits"]
    plan = read(run / "PLAN.json")
    setup = cfg["sampling"]["counterterm"]
    if not 0 <= index < setup["replicates"]:
        raise ValueError("The outside counterterm index is outside the sample")
    dest = run / "counterterms" / f"{index:04}.json"
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    repeat = index + 2
    power, size = setup["sobol_power"], setup["responses"]
    points = 2**power
    beam = cfg["collision"]["sqrt_s_GeV"]
    native = Path(plan["transport_binaries"]["native_if"]["path"]).parent
    provider = requests.rate_provider(str(Path(plan["rate_parent"]) / "first_rates.so"),
                                      plan["environment"]["LHAPDF_DATA_PATH"])
    tables = HardTables(run / "input_tables", cfg)
    dim = len(fields(plan["measurement"]))
    counts, errors, missing = (np.zeros(dim) for _ in range(3))
    integrals = np.zeros(2)
    candidates, weights, radii = [], [], []
    flavours = cfg["sampling"]["flavors"]
    for ir, region in enumerate(REGIONS):
        for f, pdg in enumerate(flavours):
            pdf = tables.coefficient_evaluator(pdg).pdf
            seed = np.random.SeedSequence([setup["seed"], ir, repeat, f]).generate_state(1)[0]
            cube = qmc.Sobol(7, scramble=True, seed=int(seed)).random_base2(power)
            qt, gt, xq, xg, _, _, _, density, valid = pair_proposal(cube, region, cfg)
            for i in np.flatnonzero(valid):
                q, g = vector(qt[i], xq[i], beam), vector(gt[i], xg[i], beam)
                with TemporaryDirectory(prefix="direct-", dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                    seed = 361000000 + ir*10000000 + repeat*32768 + f*4096 + int(i)
                    terms = counter.counters(q, g, pdg, tables, pdf, provider, native, plan, Path(tmp), seed)
                val = np.array([float(terms[k].value) for k in ("I", "F")]) / density[i]
                integrals += val
                weight = val.sum()
                if not weight:
                    continue
                point = dict(x1=float(xq[i]), x2=float(xg[i]), p1=qt[i].tolist(), p2=gt[i].tolist())
                candidates.append((pdg, point))
                weights.append(weight)
                radii.append(sum(terms[k].error for k in ("I", "F")) / density[i])
    total = math.fsum(map(abs, weights))
    if total:
        rng = np.random.default_rng(np.random.SeedSequence([setup["resample_seed"], repeat]))
        chosen = rng.choice(len(weights), size=size, p=np.abs(weights) / total)
        # The mismatch between candidate and resampled densities cancels in the event weight.
        proxy = dict(plan, rng_index_offset=plan["rng_index_offset"] + 8_000_000)
        for i, j in enumerate(chosen):
            pdg, point = candidates[j]
            pdf = tables.coefficient_evaluator(pdg).pdf
            weight = -math.copysign(total / (points * size), weights[j])
            error = abs(weight) * radii[j] / abs(weights[j])
            draw = dict(pdg=pdg, global_index=counterterm_response_index(setup, index, i),
                        key=f"C_{repeat}_{i}")
            states = requests.hard_requests(requests.real_point(point), pdg, pdf, weight, error,
                                           channel="MC_direct_outside")
            with TemporaryDirectory(prefix="counter-hadron-", dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                for k, state in enumerate(states):
                    term = state["terms"][0]
                    w, e = float(term["weight"]), float(term["error"])
                    for history in range(plan["histories"]):
                        path = Path(tmp) / f"{k}-{history}"
                        response = requests.run_response(draw, state, k, history, path, proxy, {})
                        norm = plan["histories"] * plan["fragments"]
                        for record in response["records"]:
                            values = np.asarray(observables(record["counts"]))
                            bound = np.asarray(record.get("observable_upper", np.zeros(dim)))
                            counts += w * values / norm
                            missing += (abs(w) + e) * bound / norm
                            errors += e * values / norm
    save(dest, dict(values=counts.tolist(), errors=errors.tolist(), missing=missing.tolist(),
                    proposals=points * len(REGIONS) * len(flavours), responses=size if total else 0,
                    ISR=float(integrals[0]/points), FSR=float(integrals[1]/points)))
    print(f"Outside replicate {index}: ISR={integrals[0]/points:.8g}, FSR={integrals[1]/points:.8g}", flush=True)
