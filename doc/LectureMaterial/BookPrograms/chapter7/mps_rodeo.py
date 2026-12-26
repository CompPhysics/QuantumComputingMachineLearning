"""Section 7.7.8. Compare DMRG, resolution refinement and nucleation before rodeo."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mps_paths import (MODELS, CAPS, SEED_CAPS, Input, Paths, direct, restrict,
                       specialized_seed)
from mps_filter import Filter
from rodeo_checks import count
from circuit import Circuit

TARGET = .9999
GRID = 32
TICK = .125
LIMIT = 100


def even_hubbard():
    """Swap up and down in the Neel product and take the even combination.

    In spin-major order the second word is the bitwise complement of the
    first. The two blocks each contain two fermions, so exchange has sign +.
    """
    circ = Circuit(8).h(0)
    for j in range(1, 8):
        circ.cnot(0, j)
    for j in (0, 2, 5, 7):
        circ.x(j)
    return Input("hubbard", "even", restrict("hubbard", circ.run().psi), 7)


@lru_cache(None)
def inputs(name):
    """The five main routes, followed by the additional controls."""
    cap = CAPS[name]
    p = Paths(name)
    items = [direct(name), direct(name, cap), p.seed, p.evolve("refine"), p.evolve("grow"),
             replace(direct(name, 2*cap), route="double"), specialized_seed(name),
             direct(name, None, True), direct(name, cap, True)]
    if name == "hubbard":
        items.append(even_hubbard())
    return {x.route: x for x in items}


@lru_cache(None)
def filter_for(name, r=2, tick=TICK):
    """Change the splitting while keeping the distribution of physical times fixed.

    r=0 uses exact evolution at every grid point. The absolute phase is kept.
    r>=1 uses r symmetric substeps per tick, including in the CNOT price.
    """
    count(r, "r")
    model = MODELS[name]
    if r == 0:
        return Filter(model.H, dt=tick)
    return Filter(model.H, lambda h: np.linalg.matrix_power(model.step(h/r), r),
                  r*model.CONTROLLED_CNOT, dt=tick)


def history(x, r=2, target=None, cycles=LIMIT, K=GRID, tick=TICK):
    """Average over all times and immediate restarts for one fixed input."""
    if x.cnot is None:
        raise ValueError("An exact-slice preparation has no digital gate price")
    f = filter_for(x.name, r, tick)
    return f.history(x.psi, f.E[0] if target is None else target, cycles, K, x.cnot)


def first_hit(rows, goal=TARGET):
    """The requested fidelity may hold already at zero, or never in the scan."""
    if not 0 < goal <= 1:
        raise ValueError("Expected 0 < goal <= 1")
    return next((row for row in rows if row["fidelity"] >= goal), None)


def hubbard_dimer_costs(T=5., slices=40):
    """Compare the same grown state from two loaders at a supplied resonance.

    Build the two preparations independently. A change in the seed circuit
    saves its gate difference on every restart, including the successful run.
    """
    path = Paths("hubbard")
    grown = path.evolve("grow", T, slices)
    model = path.model
    simple = Input("hubbard", "simple+grow", model.growth(T, slices),
                   model.SEED_CNOT + slices*model.GROWTH_CNOT)
    overlap = abs(np.vdot(grown.psi, simple.psi))**2
    if not np.isclose(overlap, 1., atol=1.e-11, rtol=0.):
        raise ArithmeticError("The two growth paths ended in different states")
    rows = history(grown)
    hit = first_hit(rows)
    if hit is None:
        raise ValueError("No crossing within the filter scan")
    m = hit["cycles"]
    other = history(simple, cycles=m)[-1]
    return dict(overlap=overlap, error=rows[0]["error"], weight=rows[0]["fidelity"],
                cycles=m, acceptance=hit["acceptance"], fidelity=hit["fidelity"],
                per_attempt=grown.cnot-simple.cnot, original_cost=hit["cnot"],
                simple_cost=other["cnot"], saving=hit["cnot"]-other["cnot"])


def summary(x, rows, goal=TARGET):
    """Keep unsuccessful scans distinct from preparations that met the target."""
    hit = first_hit(rows, goal)
    final = hit if hit is not None else rows[-1]
    return dict(model=x.name, route=x.route, cap=x.chi, old_or_full_sweeps=x.sweeps,
                work=x.work, prep=x.cnot, training_evaluations=x.training,
                initial_weight=rows[0]["fidelity"], initial_error=rows[0]["error"],
                reached=hit is not None, **final)


def comparison():
    """Report the first successful length. Include failed scans at the limit."""
    data, histories = [], {}
    for name in MODELS:
        for route, x in inputs(name).items():
            rows = history(x)
            histories[name, route] = rows
            data.append(summary(x, rows))
    return data, histories


def path_scan(times=(1, 2, 5, 10, 20, 40)):
    """Vary coarse accuracy and physical time independently of the slice width."""
    for name, cap in SEED_CAPS.items():
        for chi in (cap//2, cap):
            p = Paths(name, chi)
            psi0 = p.seed.psi
            for route in ("refine", "grow"):
                for T in times:
                    count(T, "time", 1)
                    y = p.evolve(route, T, 8*T)
                    z = p.evolve(route, T, 8*T, exact=True)
                    yield dict(model=name, route=route, cap=chi, T=T, slices=8*T,
                               coarse_weight=p.ref.initial_ground_weight, residual=p.residual,
                               seed_weight=p.ref.overlap(psi0), prep=y.cnot,
                               weight=p.ref.overlap(y.psi), exact_slice_weight=p.ref.overlap(z.psi),
                               state_infidelity=1-abs(np.vdot(y.psi, z.psi))**2)


def hubbard_scan():
    """Step-size study and a deliberately mistuned resonance on the same grid."""
    f = filter_for("hubbard")
    x = inputs("hubbard")["MPS"]
    setting = np.vdot(x.psi, f.H @ x.psi).real
    for route in ("product", "even", "MPS", "grow"):
        x = inputs("hubbard")[route]
        for r, center, energy in ((0, "ground", f.E[0]), (1, "ground", f.E[0]),
                                  (2, "ground", f.E[0]), (4, "ground", f.E[0]),
                                  (2, "DMRG", setting)):
            for row in history(x, r, energy):
                yield dict(route=route, r=r, center=center, setting=energy, **row)


def sample_checks(repeats=4096):
    """Independent trials at fixed cycle counts, without estimating fidelity on hardware."""
    count(repeats, "attempts", 1)
    for n, name in enumerate(MODELS):
        f = filter_for(name)
        for i, route in enumerate(("product", "MPS")):
            x = inputs(name)[route]
            rows = history(x)
            hit = first_hit(rows)
            if hit is None:
                raise ArithmeticError("No reference length in the scan")
            m = hit["cycles"]
            draws = f.sample(x.psi, f.E[0], m, repeats, seed=8708+2*n+i, K=GRID)
            price = (x.cnot*repeats/draws["accepted"] + f.step_cost*draws["steps"]
                     if draws["accepted"] else np.inf)
            yield dict(model=name, route=route, cycles=m, trials=repeats,
                       expected_acceptance=hit["acceptance"], expected_fidelity=hit["fidelity"],
                       expected_cost=hit["cnot"], sample_cost=price, **draws)
