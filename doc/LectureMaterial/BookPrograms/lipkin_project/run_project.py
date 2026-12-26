"""Reproducible stages for FYS5419/9419. Run with --help for the interface."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from project_states import ANCHOR, Source, prepare, energy_shots, check_conventions
from project_dynamics import quench, vqe_step, spectral
from project_kernels import KernelFit
from project_learning import Encoder, Plan, select, score

CAPS = (0, 2, 4)              # 0 is the exact control
TESTS = ("interpolation", "gap", "extrapolation")
KERNELS = ("linear", "ideal", "finite")


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources(split):
    return {d: prepare(d, split) for d in CAPS}


def make_training(out):
    """Save the common data product of the first part of the course."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check_conventions()
    train = sources("train")
    rows = []
    for d, s in train.items():
        s.save(out / f"train_D{d}.npz")
        for i, chi in enumerate(s.chi):
            rows.append(dict(D=d, grid_index=s.index[i], chi=chi, energy=s.energy[i],
                             excess=s.energy[i]-s.exact_energy[i], variance=s.variance[i],
                             w0=s.fidelity[i], leakage=s.leakage[i], sweeps=s.sweeps[i],
                             converged=s.converged[i]))
    table(out/"training.csv", rows)
    return train


def load_training(out):
    return {d: Source.load(Path(out)/f"train_D{d}.npz") for d in CAPS}


def anchor_inputs(train):
    return {"product": np.eye(1, 256)[0],
            **{f"D={d}" if d else "exact": s.states[s.at(ANCHOR)]
               for d, s in train.items()}}


def physics(out, train):
    """Give the same references to VQE, QPE and the resonance filter."""
    out = Path(out)
    rows, clocks, filters = [], [], []
    for name, x in anchor_inputs(train).items():
        v = vqe_step(x)
        # Fresh verification shots only. The optimizer used ideal expectations.
        observed = energy_shots(v["state"], seed=5419 + len(rows))
        rows.append(dict(source=name, initial=v["initial"], optimized=v["energy"],
                         angle=v["theta"], evaluations=v["evaluations"], **observed))
        for bits in range(8, 14):
            r = spectral(x, bits=bits)
            clocks.append(dict(source=name, bits=bits, **{k: r[k] for k in
                          ("w0", "spacing", "hit", "nearest", "clock_fidelity", "qpe_time")}))
        for delta in (0., .25, 1.):
            r = spectral(x, detuning=delta)
            filters.append(dict(source=name, detuning=delta, **{k: r[k] for k in
                           ("survival", "fidelity", "attempts", "cycles", "rodeo_time")}))
    mesh = []
    for steps in (2, 4, 8, 16, 32):
        q = quench(steps)
        q.pop("state")
        mesh.append(dict(steps=steps, **q))
    for name, data in (("vqe", rows), ("clock", clocks), ("filter", filters), ("quench", mesh)):
        table(out/(name+".csv"), data)
    return rows, clocks, filters, mesh


def fit_stage(out, tolerance=.001, per_pair=1000):
    """Fit using saved training preparations and a separate validation bank."""
    out = Path(out)
    train = load_training(out)
    val = sources("validation")
    plan = select(train, val, tolerance, per_pair)
    metrics, _ = score(plan, val, "validation")
    table(out/"validation_encoder.csv", plan.validation)
    table(out/"validation_kernel.csv", metrics)
    decision = dict(selected_D_K=plan.selected, tolerance=tolerance, per_pair=per_pair,
                    ridges={str(d): {name: fit.ridge for name, fit in models.items()}
                            for d, models in plan.kernels.items()})
    (out/"choices.json").write_text(json.dumps(decision, indent=2)+"\n")
    # Save the fitted arrays themselves. Testing does not run a new fit.
    data = {"choices": json.dumps(decision), "train_chi": plan.train_chi,
            "train_y": plan.train_y}
    for d in CAPS:
        data[f"x_{d}"] = train[d].states
        for k in (2, 4):
            enc = plan.encoders[d, k]
            data[f"basis_{d}_{k}"] = enc.basis
            data[f"loss_{d}_{k}"] = [enc.loss, enc.bound]
        for name, fit in plan.kernels[d].items():
            data[f"alpha_{d}_{name}"] = fit.alpha
            data[f"val_{d}_{name}"] = fit.validation_rmse
    np.savez_compressed(out/"frozen.npz", **data)
    return plan, metrics


def load_plan(out):
    out = Path(out)
    kernels, encoders = {}, {}
    with np.load(out/"frozen.npz", allow_pickle=False) as saved:
        decisions = json.loads(str(saved["choices"]))
        if decisions != json.loads((out/"choices.json").read_text()):
            raise ValueError("choices.json disagrees with the saved fit")
        chi, y = saved["train_chi"], saved["train_y"]
        for d in CAPS:
            kernels[d] = {}
            for name in KERNELS:
                kernels[d][name] = KernelFit(
                    "linear" if name == "linear" else "fidelity", saved[f"x_{d}"],
                    saved[f"alpha_{d}_{name}"], decisions["ridges"][str(d)][name],
                    float(saved[f"val_{d}_{name}"]))
            for k in (2, 4):
                encoders[d, k] = Encoder(saved[f"basis_{d}_{k}"], *saved[f"loss_{d}_{k}"])
    choice = decisions["selected_D_K"]
    return Plan(kernels, encoders, tuple(choice) if choice else None, [], decisions["per_pair"], chi, y)


def evaluate(out):
    """Apply the frozen models to three disjoint test groups."""
    out = Path(out)
    plan = load_plan(out)
    for d, source in load_training(out).items():
        if (not np.array_equal(plan.kernels[d]["ideal"].train, source.states)
                or not np.array_equal(source.chi, plan.train_chi)):
            raise ValueError("Training data changed after fitting. Repeat the fit stage.")
    regressions, compressions = [], []
    for part in TESTS:
        a, b = score(plan, sources(part), part)
        regressions.extend(a)
        compressions.extend(b)
    table(out/"test_kernel.csv", regressions)
    table(out/"test_encoder.csv", compressions)
    return regressions, compressions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "physics", "fit", "test", "all"))
    parser.add_argument("--out", type=Path, default=Path("lipkin_results"),
                        help="use a separate folder for each experimental protocol")
    parser.add_argument("--tolerance", type=float, default=.001,
                        help="mean validation rejection criterion in the fit stage")
    parser.add_argument("--shots", type=int, default=1000,
                        help="shots per query-training pair in the fit stage")
    opt = parser.parse_args()
    out = opt.out
    if opt.stage in ("prepare", "all"):
        train = make_training(out)
        print("Training rows per source", len(train[0].index))
    if opt.stage in ("physics", "all"):
        rows, _, _, _ = physics(out, load_training(out))
        for row in rows:
            print(f"{row['source']:>8}  E = {row['initial']:.8f} -> {row['optimized']:.8f}")
    if opt.stage in ("fit", "all"):
        plan, _ = fit_stage(out, opt.tolerance, opt.shots)
        print("Eligible encoder selected (D,K)", plan.selected)
    if opt.stage in ("test", "all"):
        reg, enc = evaluate(out)
        for r in enc:
            if r["selected"]:
                print(f"{r['split']:>14}  mean rejection {r['rejection']:.7f}")
    print("Files in", out.resolve())


if __name__ == "__main__":
    main()
