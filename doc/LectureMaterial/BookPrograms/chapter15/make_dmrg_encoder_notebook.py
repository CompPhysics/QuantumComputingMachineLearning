"""Build the FYS5419 Chapter 15 laboratory on DMRG and autoencoders."""
from hashlib import sha256
from textwrap import dedent

import nbformat as nbf


def build():
    nb = nbf.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    })

    def add(kind, text):
        source = dedent(text).strip()
        cell = kind(source)
        cell.id = sha256(source.encode()).hexdigest()[:12]
        nb.cells.append(cell)

    def md(text):
        add(nbf.v4.new_markdown_cell, text)

    def code(text):
        add(nbf.v4.new_code_cell, text)

    md(r"""
    # Can the encoder learn an error in the state preparation?

    **FYS5419/9419 · Section 15.2.2** · Chapters 1–3 and 12

    A low rejection probability can mean that we have compressed the wrong family accurately. We will change the accuracy of the DMRG solver, keep the encoder size fixed and test it on known states. Then we will change the size of the latent register.

    Use NumPy and Matplotlib in a fresh kernel. The computations below use the course programs, exact probabilities and eight physical qubits. No hardware calls or gradient training are required.
    """)
    code("""
    from pathlib import Path
    import sys
    import numpy as np
    from IPython.display import display, Image

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter15/dmrg_encoder.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Keep this notebook beside the course program tree.")
    sys.path[:0] = [str(root/"BookPrograms"/name)
                    for name in ("chapter1", "chapter3", "chapter12", "chapter15", "common")]
    from first_experiment import retained_weights
    from dmrg_models import exact, make_model
    from mps_tools import schmidt_weights
    from lipkin_family import LipkinFamily
    from staircase import block_cut
    from dmrg_encoder import compare, dmrg_state, plot
    """)
    md(r"""
    ## 1. Decide what the column index means

    In Exercise 1-4 one column index labels the second spin. The other labels a choice between the two phases $0$ and $\delta$. In each matrix, the square of the largest singular value is the best weight retained in one direction. Which of the two weights depends on $\delta$?
    """)
    code("""
    print("delta      spin cut     preparation label")
    for delta in (0., np.pi/2, np.pi):
        spin, label = retained_weights(delta)
        print(f"{delta:5.2f}      {spin:7.5f}       {label:7.5f}")
        assert np.isclose(label, (1 + abs(np.cos(delta/2))) / 2)
    """)
    md(r"""
    ## 2. Check the physical state before compressing it

    Chapter 12 uses $N=8$, $\varepsilon=1$, $W=0$ and $V=-\chi/7$. Keep $\chi$ for the coupling and $D$ for the bond cap in the DMRG preparation. At $\chi=1.2$, compare the Chapter 3 search over even quasispin sectors with the Chapter 12 symmetric ground state embedded in the full eight-qubit register. The squared overlap removes any global phase.
    """)
    code("""
    family = LipkinFamily()
    j = int(np.argmin(abs(family.chi - 1.2)))
    coupling = family.chi[j]
    energy, psi = exact(make_model("lipkin", 8, eps=1., W=0., V=-coupling/7))
    physical = family.physical() @ family.states[j]
    np.testing.assert_allclose(energy, family.energies[j], atol=1.e-12)
    np.testing.assert_allclose(abs(np.vdot(physical, psi))**2, 1., atol=1.e-12)
    print(f"Coupling {coupling:.2f}   energy {energy:.9f}")
    print("Training couplings", len(family.index("train")))
    assert j not in family.index("train")
    """)
    md(r"""
    **One cut or all seven?** Split the physical qubits four against four. Compare the best rejection probability on this block (Table 12.7) with the infidelity of a full DMRG state. DMRG minimizes the energy with a cap at every cut. The single-cut loss bounds the infidelity from below.
    """)
    code("""
    weights = schmidt_weights(psi, 2, 4)
    singular = np.linalg.svd(block_cut(physical, 4), compute_uv=False)
    np.testing.assert_allclose(weights, singular**2, atol=1.e-14)
    print("D      one cut       DMRG infidelity")
    for cap in (2, 4, 8):
        prepared = dmrg_state(coupling, cap)
        loss = max(0., 1 - abs(np.vdot(prepared, psi))**2)
        tail = weights[cap:].sum()
        print(f"{cap}    {tail:11.4g}      {loss:11.4g}")
        assert loss + 1.e-12 >= tail
    """)
    md(r"""
    ## 3. Reproduce Figure 15.2

    Switch from a physical cut of one state to the cut between the entire system and the coupling label. Fit a staircase encoder to **only the 26 training couplings**. The intermediate register keeps up to eight directions. The final register retains $K=2$ directions, one qubit.

    Each row uses the same fitted projector on two sets of states at identical coupling values. The first column measures loss on the fitting inputs. The second uses exact ground states at the same couplings. Neither column measures extrapolation.
    """)
    code("""
    rows = {d: compare(d) for d in (2, 4, 8, None)}
    print("Source      fitting inputs    exact at same couplings")
    for d, row in rows.items():
        print(f"{str(d or 'exact'):>6}       {row['fit']:.8f}          {row['train']:.8f}")
    print(f"Exact ensemble bound {rows[None]['bound']:.8f}")
    np.testing.assert_allclose(rows[8]["score"], rows[None]["score"], atol=1.e-10)
    assert rows[2]["fit"] < rows[None]["bound"] < rows[2]["train"]
    """)
    md(r"""
    The $D=2$ fitting loss is smaller than the optimum for the exact ensemble. Explain why this is possible using the two density matrices. The trash test estimates $1-\langle\psi|P_D|\psi\rangle$. A decoder that keeps every outcome requires a separate reconstruction test.

    ## 4. Change one resource and then evaluate it

    This is a replay of the published experiment. Fix $D=4$ and a validation tolerance of $10^{-3}$. Choose the smaller latent register that passes on the exact validation states. Restrict the choice to one or two latent qubits. No test scores enter the selection rule.
    """)
    code("""
    tolerance = 1.e-3
    candidates = {2: rows[4], 4: compare(4, latent=4)}
    for k, r in candidates.items():
        print(f"K={k}, mean validation rejection {r['validation']:.8f}")
    eligible = [k for k in candidates if candidates[k]['validation'] <= tolerance]
    chosen = min(eligible) if eligible else None
    print("Selected K", chosen)
    """)
    code("""
    if chosen is not None:
        r = candidates[chosen]
        for region in ("gap", "extra"):
            print(f"{region:6} {r[region]:.8f}  meets tolerance: {r[region] <= tolerance}")
    else:
        print("No candidate met the validation criterion.")
    plot(rows)
    display(Image(filename=str(root/"BookFigures/chapter15/dmrg_encoder.png")))
    """)
    md(r"""
    The grey intervals denote the gap and the extrapolation region. The short ticks show the training couplings. The plot compares the sources at **one latent qubit** even if you change the validation tolerance.

    **Discuss.** Why does validation at couplings within the training range give so little assurance above $\chi=1.8$? For a follow-up, keep $K$ fixed and change only $D$. Then keep $D$ fixed and change only $K$. Report the mean loss and the worst point in each interval. If these results inform another choice of model, reserve a fresh grid of couplings to test it.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
