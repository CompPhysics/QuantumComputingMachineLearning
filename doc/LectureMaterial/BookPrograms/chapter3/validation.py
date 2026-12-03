"""Independent checks for Chapter 3: formulas against explicit small matrices.

Run with NumPy only. Tests signs, model sectors, CID dimensions, HF derivatives,
complex CCD equations, size consistency and a UCC/Trotter counterexample.
"""
import pathlib
import sys
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
import itertools
import numpy as np
from fockspace import FockSpace, SlaterBasis
from models import LipkinModel, PairingModel, HubbardModel, HeisenbergModel
from hartreefock import HartreeFock
from coupledcluster import CCD, UnitaryCC
from fci import NonInteractingCopies, truncated_ci, lanczos
from matrixfunctions import expm


def random_integrals(rng, n):
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h = (h + h.conj().T) / 2
    v = rng.normal(size=(n,)*4) + 1j*rng.normal(size=(n,)*4)
    v -= v.transpose(1, 0, 2, 3).copy()
    v -= v.transpose(0, 1, 3, 2).copy()
    v = (v + v.transpose(2, 3, 0, 1).conj()) / 2
    return h, v


def check_signs_and_sectors():
    fs = FockSpace(4)
    sb = SlaterBasis(4, 2)
    for state in range(16):
        for kind, p in itertools.product('+-', range(4)):
            sign, new = sb.apply([(kind, p)], state)
            expected = np.zeros(16)
            if sign:
                expected[new] = sign
            actual = (fs.create(p) if kind == '+' else fs.annihilate(p))[:, state]
            assert np.allclose(expected, actual)
    rng = np.random.default_rng(31)
    h, v = random_integrals(rng, 4)
    H = fs.hamiltonian(h, v)
    sec = fs.sector(2)
    assert np.allclose(sb.hamiltonian_matrix(h, v), H[np.ix_(sec, sec)])
    for n_up in range(5):
        hm = HeisenbergModel(4, h=0.7)
        states, Hs = hm.sector_matrix(n_up)
        assert all(format(k, '04b').count('0') == n_up for k in states)
        assert np.allclose(Hs, hm.full_matrix()[np.ix_(states, states)])
    lip = LipkinModel(4, eps=2, V=-1/3, W=-1/4)
    assert np.allclose(np.diag(lip.quasispin_matrix()), [-4, -2.75, -1, 1.25, 4])
    assert abs(np.linalg.eigvalsh(lip.quasispin_matrix())[0] - lip.exact(4)[0]) < 1e-12
    pm = PairingModel(4)
    dims = [truncated_ci(pm, 4, pm.reference(2), k)[1] for k in range(5)]
    assert dims == [1, 17, 53, 69, 70]
    assert truncated_ci(pm, 4, pm.reference(2), 2, levels=(0, 2))[1] == 37
    z = rng.normal(size=6) + 1j*rng.normal(size=6)
    mat = sb.hamiltonian_matrix(h, v)
    assert np.allclose(lanczos(mat, z, 6), np.linalg.eigvalsh(mat))
    # Two-site superexchange: one singlet shifted by -J, three triplets unshifted.
    hub = HubbardModel(2, t=1, U=1000)
    assert abs(hub.exact(2)[0] / (4/1000) + 1) < 5e-6
    print('Signs, complex sector matrices, Lipkin, CI dimensions, Lanczos and superexchange: passed')


def check_hf():
    rng = np.random.default_rng(32)
    h, v = random_integrals(rng, 4)
    fs = FockSpace(4); ref = fs.determinant([0, 1]); H = fs.hamiltonian(h, v)
    hf = HartreeFock(h, v, 2)
    # Functional and Thouless gradient against the full Fock-space state.
    Q, _ = np.linalg.qr(rng.normal(size=(4,4)) + 1j*rng.normal(size=(4,4)))
    t = 0.03*(rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2)))
    psi, _ = hf.thouless_state(Q, t, fs)
    orbitals = Q[:, :2] + Q[:, 2:] @ t
    Cocc, _ = np.linalg.qr(orbitals)
    rho = Cocc @ Cocc.conj().T
    assert abs(hf.energy(rho) - (np.vdot(psi,H@psi)/np.vdot(psi,psi)).real) < 1e-11
    # Construct a canonical stationary reference by cancelling f off-diagonals.
    f = hf.fock_matrix(np.diag([1,1,0,0]))
    hstat = h - f + np.diag([-2.,-1.,1.,2.])
    hf = HartreeFock(hstat, v, 2)
    assert hf.brillouin(np.eye(4)) < 1e-12
    M = hf.stability_matrix(np.eye(4))
    assert np.allclose(M, M.conj().T)
    t = rng.normal(size=(2,2)) + 1j*rng.normal(size=(2,2))
    tv = t.ravel(); doubled = np.r_[tv, tv.conj()]
    quadratic = (0.5*np.vdot(doubled, M@doubled)).real
    Eref = hf.energy(np.diag([1,1,0,0]))
    energies=[]
    for step in [-1e-4, 1e-4]:
        Cocc, _ = np.linalg.qr(np.eye(4)[:,:2]+step*np.eye(4)[:,2:]@t)
        energies.append(hf.energy(Cocc@Cocc.conj().T))
    numeric = (sum(energies)/2-Eref)/1e-8
    assert abs(numeric-quadratic) < 2e-5, (numeric, quadratic)
    # Complex noninteracting eigenvectors must survive the solver.
    hf0=HartreeFock(h, np.zeros((4,)*4), 2)
    C, eps, E, _=hf0.solve()
    assert abs(E-np.linalg.eigvalsh(h)[:2].sum()) < 1e-10
    assert hf0.brillouin(C) < 1e-10
    try:
        hf0.solve(maxiter=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError('HF must report an unconverged iteration')
    # Wick bound on attractive reduced pairing for arbitrary complex determinants.
    J=np.kron(np.eye(2),np.array([[0,1],[-1,0]]))
    for _ in range(12):
        Q,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
        P=Q[:,:2]@Q[:,:2].conj().T
        strength=(0.5*np.trace(P@J@P.T@J.conj().T)).real
        assert -1e-12 <= strength <= 1+1e-12
        pm=PairingModel(2,g=0.8)
        assert HartreeFock(pm.h,pm.v,2).energy(P) >= -0.4-1e-12
    print('HF complex functional, Thouless state, orbital Hessian and convergence checks: passed')


def check_ccd():
    rng=np.random.default_rng(33)
    for n,N in [(4,2),(6,3),(6,4)]:
        h,v=random_integrals(rng,n)
        cc=CCD(h,v,N);fs=FockSpace(n);ref=fs.determinant(range(N))
        t=0.02*(rng.normal(size=(N,N,n-N,n-N))+1j*rng.normal(size=(N,N,n-N,n-N)))
        t-=t.transpose(1,0,2,3).copy();t-=t.transpose(0,1,3,2).copy()
        T=np.zeros((fs.dim,fs.dim),complex)
        exc={}
        for i,j in itertools.combinations(range(N),2):
            for a,b in itertools.combinations(range(N,n),2):
                A=fs.create(a)@fs.create(b)@fs.annihilate(j)@fs.annihilate(i)
                exc[i,j,a,b]=A@ref
                T+=t[i,j,a-N,b-N]*A
        H=fs.hamiltonian(h,v)
        Hbar=expm(-T)@H@expm(T)
        R=cc.residual(t)-cc.D*t
        worst=0
        for (i,j,a,b),phi in exc.items():
            worst=max(worst,abs(np.vdot(phi,Hbar@ref)-R[i,j,a-N,b-N]))
        assert worst < 1e-10, (n,N,worst)
        assert abs(np.vdot(ref,Hbar@ref)-cc.E_ref-cc.energy(t)) < 1e-10
        # Hadamard expansion terminates after four commutators.
        term=H.copy(); expansion=H.copy()
        for k in range(1,6):
            term=(term@T-T@term)/k
            if k <= 4: expansion+=term
        assert np.linalg.norm(term) < 1e-12
        assert np.allclose(expansion,Hbar)
    for g in [0.25,0.5,1.0]:
        copies=NonInteractingCopies(2,g)
        order=[0,1,4,5,2,3,6,7]  # CCD requires occupied orbitals first.
        cc=CCD(copies.h[np.ix_(order,order)],copies.v[np.ix_(order,order,order,order)],4)
        dE,t,it,_=cc.solve()
        assert abs(cc.E_ref+dE-2*PairingModel(2,g=g).exact(2)[0]) < 1e-10
    print('Complex CCD tensor equations vs exp(-T)Hexp(T), BCH termination and fragment additivity: passed')


def check_ucc():
    # A two-parameter ansatz can be stationary without being an eigenstate.
    A=np.zeros((3,3));A[1,0]=1
    B=np.zeros((3,3));B[2,1]=1
    ref=np.array([1.,0.,0.]);a,b=0.4,0.7
    bare=UnitaryCC(np.eye(3),[A,B],ref)
    t=np.array([a,b]);psi=bare.state(t)
    # Use a one-parameter family sigma=t*(kA+kB), but split its two terms.
    psi=bare.state(np.array([a,a]))
    dt=1e-5
    tangent=(bare.state(np.array([a+dt,a+dt]))-bare.state(np.array([a-dt,a-dt])))/(2*dt)
    r=np.cross(psi.real,tangent.real);r/=np.linalg.norm(r)
    H=np.outer(r,psi.conj())+np.outer(psi,r.conj())+10*(np.eye(3)-np.outer(psi,psi.conj()))
    ucc=UnitaryCC(H,[A,B],ref)
    assert abs(np.vdot(tangent,H@psi).real) < 1e-10
    assert ucc.energy([a+dt,a+dt])+ucc.energy([a-dt,a-dt])-2*ucc.energy([a,a]) > 0
    delta=ucc.trotter_state([a,a],1024)-psi
    assert abs(2*np.vdot(delta,H@psi).real) > 1e-6
    errors=[ucc.trotter_energy([a,a],n)-ucc.energy([a,a]) for n in [128,256,512]]
    assert abs(errors[0]/errors[1]-2)<0.02 and abs(errors[1]/errors[2]-2)<0.02
    # Ensure complex generators are anti-Hermitian after construction.
    z=UnitaryCC(np.diag([0.,1.]),[np.array([[0,0],[1j,0]])],np.array([1.,0.]))
    assert np.allclose(z.kappa[0].conj().T,-z.kappa[0])
    assert abs(np.linalg.norm(z.state([0.4]))-1)<1e-12
    print('UCC complex unitarity and stationary-manifold O(1/n) Trotter-energy counterexample: passed')


if __name__ == '__main__':
    check_signs_and_sectors()
    check_hf()
    check_ccd()
    check_ucc()
    print('All independent Chapter 3 validations passed.')
