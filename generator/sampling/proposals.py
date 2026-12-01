"""Stratified hard draws with the density of the selected phase-space proposal."""

from pathlib import Path
import json, math
import numpy as np
import mpmath as mp
from . import born as S, geometry as G
from .proposal_d import SamplerD
from .densities import density_mp as h_density_mp
from ..runtime import configure, root_s


def bank(config, model_path):
    configure(config)
    sampling = config["sampling"]
    model_path = Path(model_path)
    cuts = {"B": [], "H": []}
    labels = {"B": "physical_Born_full_mixture", "H": "unchanged_validated_protected_D"}
    if sampling["method"] == "hard_pt_window":
        from . import window

        born_draw, born_pdf = window.born_variables, window.born_density
        pair_draw, pair_pdf = window.pair_variables, window.pair_density
        low, high = sampling["hard_pt_GeV"]
        for category, legs in [("B", "pT_B"), ("H", "pT_q,pT_g")]:
            cuts[category] = [f"{low:g} < {legs} < {high:g} GeV"]
            labels[category] = f"hard_pt_{low:g}_{high:g}_{category}"
    else:
        sampler = SamplerD(json.loads(model_path.read_bytes()))
        born_draw, born_pdf = S.variables, S.density_mp
        pair_draw = sampler.variables

        def pair_pdf(variables):
            return h_density_mp(variables, sampler.model)
    tasks = []
    for category, total in [
        ("B", sampling["s_events"]),
        ("H", sampling["total_events"] - sampling["s_events"]),
    ]:
        for f, pdg in enumerate(sampling["flavors"]):
            count = total // len(sampling["flavors"]) + (f < total % len(sampling["flavors"]))
            for j in range(count):
                idx = len(tasks)
                key = f"{category}_{f}_{j:06}"
                sequence = [
                    sampling["seed"],
                    sampling["phase_seed"],
                    0 if category == "B" else 1,
                    f,
                    j,
                ]
                rng = np.random.default_rng(np.random.SeedSequence(sequence))
                if category == "B":
                    values = born_draw(rng, 1)
                    p, y, phi = map(
                        float, [values["pT"][0], values["y"][0], values["overall_phi"][0]]
                    )
                    with mp.workdps(110):
                        density = born_pdf(p, y)
                    point = dict(
                        x=p * math.exp(y) / root_s(), p=[p * math.cos(phi), p * math.sin(phi)]
                    )
                    variables = dict(
                        pT=p,
                        y=y,
                        overall_phi=phi,
                        radial_component=int(values["radial_component"][0]),
                        rapidity_broad=bool(values["rapidity_broad"][0]),
                    )
                    measure = "dy*d2p"
                else:
                    raw = pair_draw(rng, 1)
                    variables = {
                        k: str(v[0]) if k == "selected_proposal" else float(v[0])
                        for k, v in raw.items()
                    }
                    if not bool(G.support(variables)):
                        raise ArithmeticError("Proposal left physical support")
                    with mp.workdps(110):
                        density = pair_pdf(variables)
                    p, q, y, t, phi0, phi = [
                        variables[k]
                        for k in ["pT1", "pT2", "y1", "y2", "overall_phi", "delta_phi_qg"]
                    ]
                    point = dict(
                        x1=p * math.exp(y) / root_s(),
                        x2=q * math.exp(t) / root_s(),
                        p1=[p * math.cos(phi0), p * math.sin(phi0)],
                        p2=[q * math.cos(phi0 + phi), q * math.sin(phi0 + phi)],
                    )
                    measure = "dy1*d2p1*dy2*d2p2"
                if not density > 0 or not mp.isfinite(density):
                    raise ArithmeticError("Proposal density must be finite and positive")
                tasks.append(
                    dict(
                        key=key,
                        category=category,
                        pdg=pdg,
                        N=count,
                        index=j,
                        global_index=idx,
                        proposal_density=mp.nstr(density, 110),
                        point=point,
                        variables=variables,
                        proposal_measure=measure,
                        proposal=labels[category],
                        seed_sequence=sequence,
                        native_seed=sampling["native_seed"]
                        + idx * sampling.get("native_seed_stride", 1000),
                        phase="final",
                        independent_covariance_group=key,
                        hard_cuts=cuts[category],
                    )
                )
    return stratify_h(tasks, sampling) if "h_pt_GeV" in sampling else tasks


def split_flavours(total, flavours):
    return [total // len(flavours) + (i < total % len(flavours)) for i in range(len(flavours))]


def retain(index, population, count):
    """Select exactly count draws with deterministic gaps in each flavour."""
    return (index + 1) * count // population != index * count // population


def stratify_h(tasks, sampling):
    """Cover the extended hard window with four disjoint normalized proposals."""
    from . import window

    split, high = sampling["hard_pt_GeV"]
    low, upper = sampling["h_pt_GeV"]
    if (low, upper) == (split, high):
        return tasks
    flavours = sampling["flavors"]
    requested = sampling["total_events"] - sampling["s_events"]
    base_slots = sampling["total_events"]
    ranges = {"q_low": ((low, split), (split, high)),
              "g_low": ((split, high), (low, split)),
              "both_low": ((low, split), (low, split))}
    strips = dict(q_low=2 * requested // 5, g_low=2 * requested // 5)
    strips["both_low"] = requested - sum(strips.values())
    selected = {name: 2 * count // 5 for name, count in strips.items()}
    main = split_flavours(requested - sum(selected.values()), flavours)
    if any(min(split_flavours(n, flavours)) < 2 for n in selected.values()):
        raise ValueError("The extended H window requires two draws per flavour in each strip")
    draws = []
    for row in tasks:
        if row["category"] == "B":
            draws.append(row)
            continue
        f = flavours.index(row["pdg"])
        if retain(row["index"], row["N"], main[f]):
            row.update(N=main[f], rng_draw_index=row["global_index"], strip="H")
            draws.append(row)
    offset = 0
    for sector, (name, limits) in enumerate(ranges.items(), 2):
        flat = .4 if name == "both_low" else 1.
        population = split_flavours(strips[name], flavours)
        after = split_flavours(selected[name], flavours)
        for f, pdg in enumerate(flavours):
            for j in range(population[f]):
                if not retain(j, population[f], after[f]):
                    continue
                sequence = [sampling["seed"], sampling["phase_seed"], sector, f, j]
                rng = np.random.default_rng(np.random.SeedSequence(sequence))
                raw = window.pair_variables(rng, 1, limits, radial_flat=flat)
                variables = {k: str(v[0]) if k == "selected_proposal" else float(v[0]) for k, v in raw.items()}
                if not bool(G.support(variables)):
                    raise ArithmeticError(f"The {name} proposal left physical support")
                p, q, y, eta, phi, delta = (variables[k] for k in
                    ("pT1", "pT2", "y1", "y2", "overall_phi", "delta_phi_qg"))
                with mp.workdps(110):
                    density = window.pair_density(variables, limits, radial_flat=flat)
                key = f"H_{name}_{f}_{j:06}"
                point = dict(x1=p*math.exp(y)/root_s(), x2=q*math.exp(eta)/root_s(),
                             p1=[p*math.cos(phi), p*math.sin(phi)],
                             p2=[q*math.cos(phi+delta), q*math.sin(phi+delta)])
                draws.append(dict(key=key, category="H", pdg=pdg, N=after[f], index=j,
                    strip=name, rng_draw_index=base_slots+offset+j, point=point, variables=variables,
                    proposal_density=mp.nstr(density, 110), proposal_measure="dy1*d2p1*dy2*d2p2",
                    proposal=name, seed_sequence=sequence, phase="final", independent_covariance_group=key,
                    native_seed=sampling["h_strip_native_seed"]+(offset+j)*sampling["native_seed_stride"],
                    hard_cuts=[f"{a:g} < pT_{leg} < {b:g} GeV" for (a,b), leg in zip(limits, ("q", "g"))]))
            offset += population[f]
    for i, row in enumerate(draws):
        row["global_index"] = i
    if len(draws) != sampling["total_events"]:
        raise ArithmeticError("The four H proposals do not realize the requested sample size")
    return draws
