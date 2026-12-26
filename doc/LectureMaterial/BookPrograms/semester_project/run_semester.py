"""FYS5419/9419. Run one semester project or all three from the command line."""
import argparse
import csv
from pathlib import Path
import numpy as np

from families import NAMES, diagonal, warmup
from preparations import CAPS, SPLITS, Source, prepare, product, response_check
from circuits import physics
from learning import fit_encoder, select, score, save_plan, load_plan, verify_training


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources(name, split):
    return {d: prepare(name, d, split) for d in CAPS}


def make_training(name, out):
    """Only the training rows are prepared now. Keep these files between reports."""
    warmup(name)
    observed, slope = response_check(name)
    np.testing.assert_allclose(observed, slope, rtol=0., atol=1.e-7)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train = sources(name, "train")
    rows = []
    for d, s in train.items():
        s.save(out/f"train_D{d}.npz")
        measured = s.states**2 @ diagonal(name)
        for j, value in enumerate(s.values):
            rows.append(dict(model=name, D=d, grid_index=s.index[j], parameter=value,
                             energy=s.energy[j], excess=s.energy[j]-s.exact_energy[j],
                             variance=s.variance[j], w0=s.fidelity[j], gap=s.gap[j],
                             observable=measured[j], sweeps=s.sweeps[j], converged=s.converged[j]))
    table(out/"training.csv", rows)
    return train


def load_training(name, out):
    train = {d: Source.load(Path(out)/f"train_D{d}.npz") for d in CAPS}
    for d, s in train.items():
        if s.name != name or s.cap != d or not np.all(s.labels == "train") or len(s.index) != 26:
            raise ValueError("Wrong model, bond cap or training split")
    return train


def physics_stage(name, out):
    train = load_training(name, out)
    inputs = {"product": product(name)}
    inputs.update({f"D={d}" if d else "exact": s.states[s.at()] for d, s in train.items()})
    results = physics(name, inputs)
    for key, rows in zip(("vqe", "clock", "filter", "quench"), results):
        table(Path(out)/(key+".csv"), rows)
    return results


def fit_stage(name, out, tolerance=.001, per_pair=1000):
    """Compare encoder widths on the exact control. The main width stays fixed."""
    out = Path(out)
    train = load_training(name, out)
    val = sources(name, "validation")
    plan = select(train, val, tolerance=tolerance, per_pair=per_pair)
    metrics, _ = score(plan, val, "validation")
    widths = []
    for w in (8, 16):
        for k in (2, 4):
            enc = fit_encoder(name, train[0].states, latent=k, intermediate=w)
            loss, _, leak = enc.evaluate(val[0].states)
            widths.append(dict(width=w, K=k, rejection=loss.mean(), leakage=leak.mean()))
    table(out/"width.csv", widths)
    table(out/"validation_encoder.csv", plan.validation)
    table(out/"validation_kernel.csv", metrics)
    save_plan(plan, out)
    return plan, metrics, widths


def evaluate(name, out):
    """Load the frozen models. No test values participate in model selection."""
    out = Path(out)
    plan = load_plan(out)
    if plan.name != name:
        raise ValueError("The saved model belongs to a different project")
    verify_training(plan, load_training(name, out))
    regressions, encoders, diagnostics = [], [], []
    for part in SPLITS[2:]:
        bank = sources(name, part)
        for d, s in bank.items():
            diagnostics.append(dict(split=part, D=d, size=len(s.index),
                                    stable=int(s.converged.sum()), max_sweeps=max(s.sweeps),
                                    mean_w0=s.fidelity.mean(), lowest_w0=s.fidelity.min()))
        r, e = score(plan, bank, part)
        regressions.extend(r)
        encoders.extend(e)
    table(out/"test_kernel.csv", regressions)
    table(out/"test_encoder.csv", encoders)
    table(out/"test_preparation.csv", diagnostics)
    return regressions, encoders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*NAMES, "all"))
    parser.add_argument("stage", choices=("prepare", "physics", "fit", "test", "all"))
    parser.add_argument("--out", type=Path, default=Path("semester_results"),
                        help="root folder, one subdirectory per model")
    parser.add_argument("--tolerance", type=float, default=.001,
                        help="maximum mean exact validation rejection for the fit stage")
    parser.add_argument("--shots", type=int, default=1000,
                        help="query repetitions per training pair in the fit stage")
    args = parser.parse_args()
    for name in (NAMES if args.model == "all" else [args.model]):
        out = args.out/name
        print(name, out, flush=True)
        if args.stage in ("prepare", "all"):
            train = make_training(name, out)
            print("Training rows per preparation", len(train[0].index))
        if args.stage in ("physics", "all"):
            rows, _, _, _ = physics_stage(name, out)
            for r in rows:
                print(f"{r['source']:>8}  E = {r['initial']:.8f} -> {r['optimized']:.8f}")
        if args.stage in ("fit", "all"):
            plan, _, _ = fit_stage(name, out, args.tolerance, args.shots)
            print("Selected (D,K)", plan.selected)
        if args.stage in ("test", "all"):
            r, enc = evaluate(name, out)
            for row in enc:
                if row["selected"]:
                    print(f"{row['split']:>14}  mean rejection {row['rejection']:.7f}")


if __name__ == "__main__":
    main()
