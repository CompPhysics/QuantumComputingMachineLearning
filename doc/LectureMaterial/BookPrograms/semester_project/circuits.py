"""FYS5419/9419, Chapters 4–7. Circuit comparisons at training index 24.

The orbitals are in the Chapter 3 physical order. The simulated VQE,
quench and Hubbard readout apply explicit two-mode rotations. The clock
and filter use the exact spectrum in the selected charge sector. They
receive fresh copies of the input, before any variational rotation.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from families import BITS, diagonal, grid, model, sector
from dmrg_models import matrix


def _count(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Use a positive integer")
    return int(n)


def _state(name, psi):
    x = np.asarray(psi)
    if (x.shape != (256,) or x.dtype.kind not in "uifc"
            or not np.isclose(np.linalg.norm(x), 1., atol=1.e-9, rtol=0)
            or np.linalg.norm(np.delete(x, sector(name))) > 1.e-10):
        raise ValueError("Expected a normalized eight-qubit state in the target sector")
    x = x[sector(name)]
    return x / np.linalg.norm(x)


def _full(name, x):
    psi = np.zeros(256, dtype=x.dtype)
    psi[sector(name)] = x
    return psi


def _bonds(name):
    """Yield directed pairs of wires and the bond matching (unused for pairing).

    Rotate from occupied to empty in the reference string. For pairing,
    the pairs within each half occur only in H, not in the VQE layer.
    """
    if name == "pairing":
        for i, j in combinations(range(8), 2):
            yield i, j, None
    elif name == "heisenberg":
        for i in range(8):
            j = (i + 1) % 8
            yield (i, j, i % 2) if i % 2 else (j, i, i % 2)
    else:
        for i in range(4):
            for spin in (0, 1):                  # up first
                a, b = 2*i + spin, 2*((i+1) % 4) + spin
                yield (a, b, i % 2) if i % 2 == spin else (b, a, i % 2)


@lru_cache(maxsize=3)
def _anchor(name):
    """Index all allowed |10>, |01> transitions and check against the MPO."""
    ids = sector(name)
    m = model(name, grid(name)[24])
    h = matrix(m.mpo)[np.ix_(ids, ids)]
    amp = {"pairing": -.5, "heisenberg": .5, "hubbard": -1.}[name]
    check = np.diag(h.diagonal())
    gates = []
    for i, j, matching in _bonds(name):
        a = np.flatnonzero((BITS[ids, i] == 1) & (BITS[ids, j] == 0))
        b = np.searchsorted(ids, ids[a] ^ (1 << (7-i)) ^ (1 << (7-j)))
        sign = np.ones(len(a))
        if name == "hubbard":
            between = BITS[ids[a], min(i,j)+1:max(i,j)].sum(axis=1)
            sign = (-1.)**between                # Jordan–Wigner sign, also at wrap
        check[a, b] = check[b, a] = amp * sign
        gates.append((a, b, sign, matching, name != "pairing" or i < 4 <= j))
    np.testing.assert_allclose(check, h, atol=1.e-12, rtol=0)
    energies, vectors = np.linalg.eigh(h)
    return h, amp, gates, energies, vectors


def vqe_step(name, psi, angles=None):
    """One ordered real Givens layer, with a shared angle and ideal cost.

    On each directed bond |10> goes to cos(theta)|10> + sign sin(theta)|01>.
    The layer uses 16 cross-Fermi pair transfers or all eight ring transfers.
    """
    x = _state(name, psi)
    h, _, gates, _, _ = _anchor(name)
    angles = np.asarray(np.linspace(-np.pi/4, np.pi/4, 161) if angles is None else angles)
    if (angles.ndim != 1 or not angles.size or angles.dtype.kind not in "uif"
            or not np.all(np.isfinite(angles))):
        raise ValueError("Supply a finite one-dimensional angle grid")
    angles = np.unique(np.r_[angles, 0.])
    c, s = np.cos(angles), np.sin(angles)
    batch = np.repeat(x[:, None], len(angles), axis=1)
    for a, b, sign, _, active in gates:
        if active:
            sine = sign[:, None] * s
            batch[a], batch[b] = c*batch[a] - sine*batch[b], sine*batch[a] + c*batch[b]
    energies = (batch.conj() * (h @ batch)).real.sum(axis=0)
    best = np.argmin(energies)
    return dict(initial=float(np.vdot(x, h @ x).real), energy=float(energies[best]),
                theta=float(angles[best]), evaluations=len(angles),
                state=_full(name, batch[:, best]))


def _settings(name, x):
    """Yield outcome probabilities and scores in each of three settings."""
    h, amp, gates, _, _ = _anchor(name)
    yield abs(x)**2, h.diagonal()
    if name == "hubbard":
        # Givens readout diagonalizes -t times each signed exchange.
        # The disjoint bonds in a matching commute as fermionic operators.
        for matching in (0, 1):
            y, scores = x.copy(), np.zeros(len(x))
            for a, b, sign, group, _ in gates:
                if group == matching:
                    y[a], y[b] = ((y[a]-sign*y[b])/np.sqrt(2),
                                  (sign*y[a]+y[b])/np.sqrt(2))
                    scores[a] += 1.
                    scores[b] -= 1.
            yield abs(y)**2, scores
    else:
        # amp (XX + YY)/2. Score all bonds from the same complete string.
        z = 1 - 2*BITS
        scores = (amp/2) * sum(z[:, i]*z[:, j] for i, j, _ in _bonds(name))
        for phase in (1., -1j):                   # X, Y
            gate = np.array([[1., phase], [1., -phase]]) / np.sqrt(2)
            y = _full(name, x)
            for _ in range(8):
                y = (gate @ y.reshape(2, -1)).T.ravel()
            yield abs(y)**2, scores


def energy_shots(name, psi, shots=1000, seed=5419):
    """Independent verification. Use 'shots' fresh strings in each setting."""
    shots = _count(shots)
    if shots < 2:
        raise ValueError("At least two shots are needed for the sample variance")
    x = _state(name, psi)
    rng = np.random.default_rng(seed)
    estimate = mean = variance = empirical = 0.
    for probs, scores in _settings(name, x):
        probs /= probs.sum()
        center = probs @ scores
        samples = rng.choice(scores, size=shots, p=probs)
        mean += center
        estimate += samples.mean()
        variance += probs @ (scores-center)**2 / shots
        empirical += samples.var(ddof=1) / shots
    np.testing.assert_allclose(mean, np.vdot(x, _anchor(name)[0] @ x).real,
                               atol=1.e-11, rtol=0)
    return dict(estimate=estimate, se=np.sqrt(empirical), mean=mean,
                expected_se=np.sqrt(variance), copies=3*shots)


def quench(name, psi, steps, time=1.):
    """Symmetric stepping with half-diagonal phases and all transfers.

    Within the two diagonal halves take each hop half a step in order,
    then in reverse order, merging the central transfer. Count logical
    transfer rotations only. Diagonal phases and routing are separate.
    """
    steps = _count(steps)
    dt = float(time) / steps
    if not np.isfinite(dt):
        raise ValueError("Supply a finite evolution time")
    x = _state(name, psi).astype(complex)
    h, amp, gates, energies, vectors = _anchor(name)
    ref = vectors @ (np.exp(-1j*time*energies) * (vectors.T @ x))
    phase = np.exp(-.5j*dt*h.diagonal())
    sequence = gates + gates[-2::-1]
    for _ in range(steps):
        x *= phase
        for i, (a, b, sign, _, _) in enumerate(sequence):
            angle = amp * dt * (1. if i == len(gates)-1 else .5)
            c, s = np.cos(angle), -1j*sign*np.sin(angle)
            x[a], x[b] = c*x[a] + s*x[b], s*x[a] + c*x[b]
        x *= phase
    observable = diagonal(name)[sector(name)]
    exact, trotter = float(observable @ abs(ref)**2), float(observable @ abs(x)**2)
    return dict(exact=exact, trotter=trotter, error=abs(trotter-exact),
                infidelity=max(0., 1.-abs(np.vdot(ref, x))**2),
                pair_gates=len(sequence)*steps, state=_full(name, x))


def _clock(energies, weights, ground, bits, tolerance):
    """Clock unitary exp[-2πi(H+12I)/64]. Report j=(-k) mod M.

    At the three anchors a diagonal plus row-radius bound gives [2,50]
    for pairing, [-6,6] for exchange and [-8,16] for the Hubbard ring.
    """
    low, width, m = -12., 64., 2**bits
    if energies[0] < low or energies[-1] >= low+width:
        raise ValueError("Clock window does not contain the spectrum")
    fractions = (energies-low)/width
    nearest = int(np.rint(m*fractions[0])) % m
    spacing = width/m

    def response(j):
        # Normalized finite geometric sum, including the exact zero-phase limit.
        d = (fractions - j/m + .5) % 1 - .5
        return (np.sinc(m*d) / np.sinc(d))**2

    post = weights * response(nearest)
    p = float(post.sum())
    accepted = np.flatnonzero(abs(low + spacing*np.arange(m) - energies[0]) <= tolerance)
    hit = sum((float(weights @ response(j)) for j in accepted), 0.)
    return dict(spacing=spacing, hit=min(1., hit), nearest=min(1., p),
                nearest_energy=low+nearest*spacing,
                clock_fidelity=float(post[ground].sum()/p) if p > 0 else np.nan,
                qpe_time=2*np.pi*(m-1)/width)


def spectral(name, psi, bits=11, tolerance=.01, times=(.5, 1., 1.5, 2.), detuning=0.):
    """Ideal QPE and a separate resonance filter supplied E0 + detuning.

    QPE uses E0 for scoring only. The filter restarts upon failure. Each
    cycle contributes its cost weighted by survival to the previous cycle.
    """
    bits = _count(bits)
    times = np.asarray(times)
    if (bits > 20 or not np.isfinite(tolerance) or tolerance < 0
            or times.ndim != 1 or times.dtype.kind not in "uif"
            or not np.all(np.isfinite(times)) or not np.isfinite(detuning)):
        raise ValueError("Check bits (1–20), nonnegative tolerance, times and target")
    x = _state(name, psi)
    _, _, _, energies, vectors = _anchor(name)
    coeff = (vectors.T @ x).astype(complex)
    coeff /= np.linalg.norm(coeff)
    weights = abs(coeff)**2
    e0 = float(energies[0])
    ground = abs(energies - e0) < 1.e-10
    target = e0 + detuning
    result = _clock(energies, weights, ground, bits, tolerance)
    result.update(e0=e0, energy=float(energies @ weights),
                  w0=min(1., float(weights[ground].sum())), target=target)
    p, visits, duration = 1., 0., 0.
    for t in times:
        visits += p
        duration += p*abs(t)
        phase = (energies-target)*t
        factor = (1 + np.exp(-1j*phase))/2
        factor[(phase/np.pi) % 2 == 1] = 0.
        coeff *= factor
        p = min(1., float(np.vdot(coeff, coeff).real))
    if p > 0:
        result.update(survival=p, fidelity=min(1., float(np.sum(abs(coeff[ground])**2)/p)),
                      attempts=1/p, cycles=visits/p, rodeo_time=duration/p,
                      state=_full(name, vectors @ (coeff/np.sqrt(p))))
    else:
        result.update(survival=0., fidelity=np.nan, attempts=np.inf,
                      cycles=np.inf, rodeo_time=np.inf, state=None)
    return result


def physics(name, inputs):
    """VQE, clock and filter for each input. Quench the product state only."""
    rows, clocks, filters, mesh = [], [], [], []
    for source, x in inputs.items():
        v = vqe_step(name, x)
        measured = energy_shots(name, v["state"], seed=5419 + len(rows))
        rows.append(dict(source=source, initial=v["initial"], optimized=v["energy"],
                         angle=v["theta"], evaluations=v["evaluations"], **measured))
        for bits in range(8, 14):
            r = spectral(name, x, bits=bits)
            clocks.append(dict(source=source, bits=bits, **{k: r[k] for k in
                          ("w0", "spacing", "hit", "nearest", "clock_fidelity", "qpe_time")}))
        for delta in (0., .25, 1.):
            r = spectral(name, x, detuning=delta)
            filters.append(dict(source=source, detuning=delta, **{k: r[k] for k in
                           ("survival", "fidelity", "attempts", "cycles", "rodeo_time")}))
    for steps in (2, 4, 8, 16, 32):
        q = quench(name, inputs["product"], steps)
        q.pop("state")
        mesh.append(dict(steps=steps, **q))
    return rows, clocks, filters, mesh
