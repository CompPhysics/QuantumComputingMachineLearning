"""FYS5419/9419 Lipkin project, Chapters 4–7. Ideal eight-qubit comparisons.

H = Jz - chi (J+² + J-²)/14, with |0> the lower level, wire 0 on the left
and hbar = 1. We keep all 128 even-parity amplitudes, since neither a
finite-bond state nor an ordered gate layer need stay in the J=4 subspace.
Dense diagonalization supplies the exact propagator, probabilities and
scores. The two circuit approximations apply explicit two-qubit rotations.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np


N = 8
DIM = 2**N
PROMOTED = np.array([bin(i).count("1") for i in range(DIM)])
EVEN = np.flatnonzero(PROMOTED % 2 == 0)
JZ = PROMOTED[EVEN] - N / 2
WIDTH = 32.0


def _pair_indices(i, j):
    """Return corresponding |00> and |11> rows of the even-sector basis."""
    mask = (1 << (N - 1 - i)) | (1 << (N - 1 - j))
    low = np.flatnonzero((EVEN & mask) == 0)
    return low, np.searchsorted(EVEN, EVEN[low] | mask)


PAIRS = tuple(_pair_indices(i, j) for i, j in combinations(range(N), 2))


def _real(x, name):
    if not isinstance(x, (float, int, np.floating, np.integer)) or isinstance(
            x, (bool, np.bool_)) or not np.isfinite(x):
        raise ValueError(f"{name} must be a finite real number")
    return float(x)


def _count(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(x)


def _even(psi):
    psi = np.asarray(psi)
    if (psi.shape != (DIM,) or psi.dtype.kind not in "uifc"
            or not np.all(np.isfinite(psi))
            or abs(np.linalg.norm(psi) - 1) > 1.e-9
            or np.linalg.norm(psi[PROMOTED % 2 == 1]) > 1.e-10):
        raise ValueError("Expected one normalized, even-parity, eight-qubit state")
    return psi[EVEN] / np.linalg.norm(psi[EVEN])


def _full(x):
    psi = np.zeros(DIM, dtype=x.dtype)
    psi[EVEN] = x
    return psi


def hamiltonian(chi=1.44):
    """Physical Hamiltonian in ascending even-string order, no J projection."""
    h = np.diag(JZ)
    g = -_real(chi, "chi") / (N - 1)
    for lo, hi in PAIRS:
        h[lo, hi] = g
        h[hi, lo] = g
    return h


@lru_cache(maxsize=8)
def _spectrum(chi):
    return np.linalg.eigh(hamiltonian(chi))


def quench(steps, chi=1.44, time=1.0):
    """Sudden quench from |0>^8. Measure fraction promoted at the final time.

    A half step under Jz precedes 28 half steps in lexicographic pair
    order, followed by their reverse and a second Jz half step. Merge
    the central pair. Each pair rotation is counted as one logical gate.
    The reference evolves under H directly. No MPS truncation is applied.
    """
    steps = _count(steps, "steps")
    chi = _real(chi, "chi")
    dt = _real(time, "time") / steps
    energies, vectors = _spectrum(chi)
    ref = vectors @ (np.exp(-1j * time * energies) * vectors[0])
    x = np.zeros(len(EVEN), complex)
    x[0] = 1.
    phase = np.exp(-.5j * dt * JZ)
    angle = chi * dt / (N - 1)
    # H_ij = -chi (|00><11| + |11><00|)/(N-1).
    rotation = [(np.cos(a), 1j * np.sin(a)) for a in (angle/2, angle)]
    sequence = PAIRS + PAIRS[-2::-1]
    for _ in range(steps):
        x *= phase
        for k, (lo, hi) in enumerate(sequence):
            c, s = rotation[int(k == len(PAIRS)-1)]
            x[lo], x[hi] = c*x[lo] + s*x[hi], s*x[lo] + c*x[hi]
        x *= phase
    observable = PROMOTED[EVEN] / N
    exact = float(observable @ abs(ref)**2)
    trotter = float(observable @ abs(x)**2)
    return dict(exact=exact, trotter=trotter, error=abs(exact-trotter),
                infidelity=max(0., 1 - abs(np.vdot(x, ref))**2),
                pair_gates=len(sequence)*steps, state=_full(x))


def vqe_step(psi, chi=1.44, angles=None):
    """One common-angle layer of 28 exp[-i theta (XY+YX)/2] gates.

    Apply pairs in lexicographic order. A grid search uses only exact
    expectations of H. Always include zero to allow no change. On hardware
    each energy evaluation would need new preparations and measurements.
    """
    x = _even(psi)
    h = hamiltonian(chi)
    if angles is None:
        angles = np.linspace(-.2, .2, 161)
    angles = np.asarray(angles)
    if (angles.ndim != 1 or not angles.size or angles.dtype.kind not in "uif"
            or not np.all(np.isfinite(angles))):
        raise ValueError("Supply a nonempty one-dimensional real angle grid")
    angles = np.unique(np.r_[angles, 0.])
    c, s = np.cos(angles), np.sin(angles)
    batch = np.repeat(x[:, None], len(angles), axis=1)
    for lo, hi in PAIRS:
        batch[lo], batch[hi] = c*batch[lo] - s*batch[hi], s*batch[lo] + c*batch[hi]
    values = np.sum(batch.conj() * (h @ batch), axis=0).real
    best = int(np.argmin(values))
    return dict(initial=float(np.vdot(x, h @ x).real), energy=float(values[best]),
                theta=float(angles[best]), evaluations=len(angles),
                state=_full(batch[:, best]))


def _clock(energies, weights, bits, tolerance):
    """Ideal QPE. For U=exp[-2πi(H+16I)/32], relabel k as j=(-k) mod M.

    A row-sum bound 4+4|chi| < 16 guards the fixed window for |chi|<3.
    The known reference energy is used only to score the clock outputs.
    """
    m = 2**bits
    spacing = WIDTH / m
    fractions = (energies + WIDTH/2) / WIDTH
    ground = abs(energies-energies[0]) < 1.e-10
    nearest = int(np.rint(m * fractions[0])) % m

    def response(j):
        # Reduce modulo a full period before evaluating the Dirichlet kernel.
        delta = (fractions - j/m + .5) % 1. - .5
        x = m * delta
        # Enforce the exact zeros of sinc at nonzero integer arguments.
        prob = (np.sinc(x) / np.sinc(delta))**2
        prob[(x == np.rint(x)) & (x != 0)] = 0.
        return prob

    post = weights * response(nearest)
    p = float(post.sum())
    accepted = np.flatnonzero(abs(spacing*np.arange(m) - WIDTH/2 - energies[0]) <= tolerance)
    hit = sum((float(weights @ response(j)) for j in accepted), 0.)
    return dict(spacing=spacing, hit=min(1., hit), nearest=min(1., p),
                nearest_energy=spacing*nearest - WIDTH/2,
                clock_fidelity=float(post[ground].sum()/p) if p > 0 else np.nan,
                qpe_time=2*np.pi*(m-1)/WIDTH)


def spectral(psi, chi=1.44, bits=11, tolerance=.01, times=(.5, 1., 1.5, 2.),
             detuning=0.):
    """Two separate experiments on copies of the same physical state.

    hit is the probability of one QPE estimate within tolerance of E0.
    nearest is the probability of the nearest ground bin. clock_fidelity
    conditions on that bin alone. Controlled time counts absolute duration.

    Rodeo is instead supplied the target E0+detuning. After each failed
    ancilla check, restart from the original state. If P_j is survival
    through cycle j, the expected cycles per accepted copy are
    (P_0+...+P_{m-1})/P_m with P_0=1. A zero-survival branch yields no state.
    """
    chi = _real(chi, "chi")
    bits = _count(bits, "bits")
    tolerance = _real(tolerance, "tolerance")
    detuning = _real(detuning, "detuning")
    if abs(chi) >= 3 or tolerance < 0:
        raise ValueError("Use |chi| < 3 for this clock and a nonnegative tolerance")
    if bits > 20:
        raise ValueError("This explicit clock demonstration supports up to 20 bits")
    times = np.asarray(times)
    if times.ndim != 1 or times.dtype.kind not in "uif" or not np.all(np.isfinite(times)):
        raise ValueError("Use a one-dimensional array of finite real times")
    energies, vectors = _spectrum(chi)
    coeff = (vectors.T @ _even(psi)).astype(complex)
    coeff /= np.linalg.norm(coeff)
    weights = abs(coeff)**2
    ground = abs(energies-energies[0]) < 1.e-10
    e0 = float(energies[0])
    target = e0 + detuning
    result = _clock(energies, weights, bits, tolerance)
    result.update(e0=e0, energy=float(energies @ weights), w0=min(1., float(weights[ground].sum())),
                  target=target)

    p, visits, duration = 1., 0., 0.
    for t in times:
        visits += p
        duration += p*abs(t)
        phase = (energies - target) * t
        factor = (1 + np.exp(-1j * phase)) / 2
        # At an odd multiple of pi the accepted branch vanishes exactly.
        factor[(phase / np.pi) % 2 == 1] = 0.
        coeff *= factor
        p = min(1., float(np.vdot(coeff, coeff).real))
    if p > 0:
        result.update(survival=p, fidelity=min(1., float(np.sum(abs(coeff[ground])**2)/p)),
                      attempts=1/p, cycles=visits/p, rodeo_time=duration/p,
                      state=_full(vectors @ (coeff/np.sqrt(p))))
    else:
        result.update(survival=0., fidelity=np.nan, attempts=np.inf,
                      cycles=np.inf, rodeo_time=np.inf, state=None)
    return result
