"""Independent numerical checks for Chapter 5 (NumPy only beyond its modules).

Run: python BookPrograms/chapter5/validation.py
Checks complete states and conditional outputs, not just printed modal energies.
"""
import pathlib
import sys
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
import numpy as np
from qft import qft_circuit, qft_matrix, inverse_qft_circuit, bit_reverse, gate_count
from phase_estimation import (PhaseEstimation, controlled, dirichlet_probability,
                              iterative_phase_estimation, signed_phase, choose_time)
from hhl import HHL, poisson_system
from pauli import PauliSum
from qpe_models import sector_ground_state


def must_reject(fn, exception=ValueError):
    try:
        fn()
    except exception:
        return
    raise AssertionError("invalid input was accepted")


def main():
    rng = np.random.default_rng(6006)
    # Whole-unitary Fourier checks, omitted-swap order, and rigorous AQFT bound.
    for n in range(1, 6):
        F = qft_matrix(n)
        P = np.eye(2 ** n)[[bit_reverse(k, n) for k in range(2 ** n)]]
        assert np.allclose(qft_circuit(n).unitary(), F)
        assert np.allclose(qft_circuit(n, swaps=False).unitary(), P @ F)
        assert np.allclose(inverse_qft_circuit(n, swaps=False).unitary(), F.conj().T @ P)
        for d in range(1, n + 1):
            err = np.linalg.norm(qft_circuit(n, max_k=d).unitary() - F, 2)
            bound = sum((n-k+1)*2*np.pi/2**k for k in range(d+1,n+1))
            assert err <= bound + 1e-12
            assert gate_count(n, d)[1] == (d-1)*n-d*(d-1)//2
    print("PASS: full QFT, inverse swaps and input-independent truncation bound")

    # A complex eigenbasis tests conjugations that real examples cannot expose.
    V, _ = np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
    energies = np.array([-0.8, -0.21, 0.13, 0.71])
    H = (V * energies) @ V.conj().T
    psi = rng.normal(size=4)+1j*rng.normal(size=4); psi /= np.linalg.norm(psi)
    qs = PhaseEstimation.from_hamiltonian(H, 0.7, 5, method="spectral"); qs.run(psi)
    qc = PhaseEstimation.from_hamiltonian(H, 0.7, 5); qc.run(psi)
    assert np.allclose(qs.state.psi, qc.state.psi, atol=1e-12)
    phase = -energies*0.7/(2*np.pi)
    coeff = V.conj().T @ psi
    amps = np.array([np.mean(np.exp(2j*np.pi*np.arange(32)*(phase[j]-k/32)))
                     for k in range(32) for j in range(4)]).reshape(32,4)
    expected = (amps * coeff) @ V.T
    assert np.allclose(expected, qc.state.psi.reshape(32,4))
    assert np.allclose(qc.distribution(), (abs(amps)**2*abs(coeff)**2).sum(axis=1))
    k = int(np.argmax(qc.distribution()))
    assert np.allclose(qc.collapse(k), expected[k]/np.linalg.norm(expected[k]))
    for phi in [0., 1., -1/32, 0.9999999, .4999999, .3]:
        probs = dirichlet_probability(phi, 5, np.arange(32))
        assert abs(probs.sum()-1) < 1e-11 and probs.min() >= 0
    assert np.allclose(signed_phase(np.array([0,15,16,31]),5), [0,15/32,-.5,-1/32])
    print("PASS: complex-basis QPE, analytical mixture, conditional state and phase boundaries")

    # A global phase is observable after control; here it moves the clock by 1/8.
    U = np.diag(np.exp(2j*np.pi*np.array([1/8,3/8])))
    a = PhaseEstimation.from_unitary(U, 3); a.run([1,0])
    b = PhaseEstimation.from_unitary(np.exp(2j*np.pi/8)*U, 3); b.run([1,0])
    assert a.estimate()[0] == 1 and b.estimate()[0] == 2
    assert not np.allclose(controlled(U), np.exp(2j*np.pi/8)*controlled(U))
    print("PASS: controlled identity phase changes the energy readout")

    # Recycled-control measurements must keep the collapsed system, else spurious bins appear.
    U = np.diag(np.exp(2j*np.pi*np.array([1/8,6/8])))
    initial = np.array([np.sqrt(.7), 1j*np.sqrt(.3)])
    counts = np.zeros(8, int)
    for _ in range(1024):
        bits, value = iterative_phase_estimation(lambda p: np.linalg.matrix_power(U,p),1,3,initial,rng=rng)
        counts[round(8*value)] += 1
    assert counts.sum() == counts[1]+counts[6] and abs(counts[1]/1024-.7) < .05
    must_reject(lambda: iterative_phase_estimation(lambda p: np.linalg.matrix_power(U,p),1,3,initial,repeats=3))
    print("PASS: iterative QPE on a superposition (1024 seeded shots), eigenstate-only majority guard")

    # HHL with both signs and a complex eigenbasis, exactly representable phases.
    V, _ = np.linalg.qr(rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)))
    A = (V*np.array([-1.,2.])) @ V.conj().T
    b = np.array([1+2j, -0.3+0.4j])
    h = HHL(A,3,t=np.pi/4,C=1.,window="uniform").run(b)
    assert np.allclose(h.solution(), np.linalg.solve(A,b), atol=1e-12)
    assert abs(h.ancilla_fidelity-1) < 1e-12 and abs(h.clock_reset-1) < 1e-12
    assert h.residual < 1e-12
    # Generic clock: reduced density matrix and the extra clock projection differ.
    A = np.array([[1.5,.5],[.5,1.5]])
    h = HHL(A,4,window="uniform").run([1,0])
    v = h.state.psi.reshape(2,16,2)[1]
    independent_rho = sum(np.outer(row,row.conj()) for row in v)/h.success
    assert np.allclose(h.rho, independent_rho) and abs(np.trace(h.rho)-1) < 1e-12
    assert np.linalg.eigvalsh(h.rho).min() >= -1e-12
    assert np.isclose(h.joint_success, h.success*h.clock_reset)
    assert np.allclose(h.solution(), v[0]/h.C)
    assert not np.allclose(h.solution(), np.sqrt(h.success)*h.x/h.C)
    print("PASS: signed complex HHL and distinct ancilla-only/joint output normalization")

    # Poisson: non-eigenvector source and a relative residual, not fidelity alone.
    A, b, _, _ = poisson_system(4)
    mixed_b = b + .4j*np.array([1,-1,1,-1])
    h = HHL(A,9).run(mixed_b)
    assert np.linalg.norm(h.solution()-np.linalg.solve(A,mixed_b))/np.linalg.norm(np.linalg.solve(A,mixed_b)) < 2e-3
    assert h.residual < 2e-3
    # Complex-frequency resolvent requires the Hermitian embedding stated in the text.
    A = (.3+.4j)*np.eye(2)-np.array([[.5,.2],[.2,-.5]])
    emb = np.block([[np.zeros((2,2)), A], [A.conj().T, np.zeros((2,2))]])
    source = np.array([1,0,0,0],complex)
    h = HHL(emb,9).run(source)
    assert np.allclose(h.solution()[2:], np.linalg.solve(A,source[:2]), atol=2e-3)
    assert np.linalg.norm(h.solution()[:2]) < 2e-3
    print("PASS: mixed-source Poisson residual and complex-frequency Hermitian embedding")

    for fn in [lambda:qft_circuit(0), lambda:gate_count(3,0),
               lambda:PhaseEstimation.from_hamiltonian([[1,1],[0,2]],1,3),
               lambda:PhaseEstimation.from_unitary(np.diag([1,2]),3),
               lambda:PhaseEstimation.from_unitary(np.eye(3),3),
               lambda:PhaseEstimation.from_unitary(np.eye(2),0),
               lambda:PhaseEstimation.from_unitary(np.eye(2),3,method="typo"),
               lambda:PhaseEstimation.from_unitary(np.eye(2),3).run([0,0]),
               lambda:choose_time(PauliSum({'I':2})),
               lambda:choose_time(PauliSum({'Z':1}),s=1),
               lambda:HHL(np.diag([0,1]),3), lambda:HHL(A,3),
               lambda:HHL(np.eye(2),3,window="typo"),
               lambda:HHL(np.eye(2),3,C=2),lambda:HHL(np.eye(2),3,t=np.pi),
               lambda:HHL(np.eye(2),3).run([0,0]),
               lambda:sector_ground_state(PauliSum({'XI':1}),1)]:
        must_reject(fn)
    must_reject(lambda:PhaseEstimation.from_unitary(np.eye(2),3).distribution(),RuntimeError)
    q = PhaseEstimation.from_unitary(np.eye(2),3);q.run([1,0])
    must_reject(lambda:q.collapse(1))
    print("PASS: invalid physical inputs and impossible conditioning rejected")
    print("All Chapter 5 independent validation checks passed.")


if __name__ == '__main__':
    main()
