"""Chapter 3, Secs. 3.7-3.8: independent checks of encodings, circuits, symmetries and statistics.

Run with NumPy and Matplotlib. These tests compare against explicit matrix
identities or independently constructed basis transformations, including cases
that the real, number-conserving teaching examples alone would not expose.
"""
import sys, pathlib, itertools
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
import numpy as np
import gates as G
from circuit import Circuit
from pauli import PauliSum, string_matrix
from jordanwigner import JordanWigner, ParityMapping, BravyiKitaev
from fockspace import FockSpace
from models import PairingModel, HeisenbergModel, add_term
from mapped_models import one_hot_encoding, binary_encoding, compact_pairing, sector_spectrum
from pauli_circuits import (pauli_rotation, trotter_step, measure_group, energy_from_shots,
                           sector_ground_state, measurement_variances, ucc_pair_circuit)
from statevector import StateVector
from matrixfunctions import expm_antihermitian, expm_hermitian


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid input was silently accepted")


def basis_indices(n, number):
    return [k for k in range(2**n) if bin(k).count('1') == number]


def run_checks():
    rng = np.random.default_rng(412)
    # Complex operator algebra and decomposition, including zero operators.
    for n in (1,2,3):
        A = rng.normal(size=(2**n,2**n)) + 1j*rng.normal(size=(2**n,2**n))
        B = rng.normal(size=A.shape) + 1j*rng.normal(size=A.shape)
        P,Q = PauliSum.from_matrix(A),PauliSum.from_matrix(B)
        psi = rng.normal(size=2**n)+1j*rng.normal(size=2**n)
        assert np.allclose(P.matrix(),A)
        assert np.allclose((P*Q).matrix(),A@B)
        assert np.allclose(P.apply(psi),A@psi)
        assert np.allclose(P.expectation(psi),np.vdot(psi,A@psi))
    assert PauliSum.from_matrix(np.zeros((4,4))).n == 2
    rejects(lambda: PauliSum({'XX':1},1))
    rejects(lambda: PauliSum.from_matrix(np.eye(3)))
    rejects(lambda: PauliSum.identity(2)*PauliSum.identity(1))
    print('Complex Pauli algebra, matrix-free expectations and dimension guards passed.')

    # Three encodings compared using explicit occupation-to-parity permutations.
    for n in (3,4,5):
        fs=FockSpace(n); jw=JordanWigner(n); pm=ParityMapping(n); bk=BravyiKitaev(n)
        parity=np.zeros((2**n,2**n))
        for k in range(2**n):
            bits=np.array([int(x) for x in format(k,f'0{n}b')])
            enc=np.cumsum(bits)%2
            parity[int(''.join(map(str,enc)),2),k]=1
        for p in range(n):
            assert np.allclose(jw.create(p).matrix(),fs.create(p))
            assert np.allclose(pm.create(p).matrix(),parity@fs.create(p)@parity.T)
            assert np.allclose(bk.create(p).matrix(),bk.P@fs.create(p)@bk.P.T)
    n=4;fs=FockSpace(n)
    h=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));h=(h+h.conj().T)/2
    v=np.zeros((n,)*4,complex)
    pairs=list(itertools.combinations(range(n),2))
    W=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6));W=(W+W.conj().T)/2
    for a,(p,q) in enumerate(pairs):
        for b,(r,s) in enumerate(pairs):add_term(v,p,q,r,s,W[a,b])
    assert np.allclose(JordanWigner(n).map_hamiltonian(h,v).matrix(),fs.hamiltonian(h,v))
    jw=JordanWigner(6)
    A=jw.create(0)*jw.create(2)*jw.annihilate(5)*jw.annihilate(3)
    assert (A+A.dagger()).max_weight()>4  # separated endpoints retain parity factors
    rejects(lambda: BravyiKitaev(9))
    print('JW, parity and BK transformations, complex integrals and nonlocal quartic weights passed.')

    # Encodings must preserve the actual matrix, not just its eigenvalues.
    H=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3));H=(H+H.conj().T)/2
    hot=one_hot_encoding(H)
    indices=[1<<(2-j) for j in range(3)]
    V=np.eye(8)[:,indices]
    assert np.allclose(V.conj().T@hot.matrix()@V,H)
    assert np.allclose(hot.matrix()@V,V@H)
    binary,_=binary_encoding(H)
    assert np.allclose(binary.matrix()[:3,:3],H)
    assert np.linalg.eigvalsh(binary.matrix())[-1]>np.linalg.eigvalsh(H)[-1]
    rejects(lambda: compact_pairing(PairingModel(2,f=.1)))
    for L in (2,3,4):
        pm=PairingModel(L,g=1)
        for count in range(L+1):
            _,matrix=pm.seniority_zero_matrix(count)
            assert np.allclose(sector_spectrum(compact_pairing(pm),count),np.linalg.eigvalsh(matrix))
    for d in (2,4,8,16):
        b=np.diag(np.sqrt(np.arange(1,d)),1);rhs=np.eye(d);rhs[-1,-1]-=d
        assert np.allclose(b@b.T-b.T@b,rhs)
    print('Complex one-hot/binary isometries, pairing sectors and truncated-boson algebra passed.')

    # Odd parity on three qubits contains one AND three pairs.
    H3=compact_pairing(PairingModel(3,g=1));U=Circuit(3).cnot(0,2).cnot(1,2).unitary()
    assert np.allclose(U@string_matrix('ZZZ')@U.conj().T,string_matrix('IIZ'))
    transformed=PauliSum.from_matrix(U@H3.matrix()@U.conj().T)
    assert all(k[-1] in 'IZ' for k in transformed.terms)
    terms={}
    for k,c in transformed.terms.items():terms[k[:-1]]=terms.get(k[:-1],0)+c*(-1 if k[-1]=='Z' else 1)
    tapered=PauliSum(terms,2)
    expected=np.sort(np.r_[sector_spectrum(H3,1),sector_spectrum(H3,3)])
    assert np.allclose(np.linalg.eigvalsh(tapered.matrix()),expected)
    theta=np.pi-np.arctan(.5);psi=G.Ry(theta)@np.array([1,0])
    assert abs(np.vdot(psi,(.5*G.I+G.Z-.5*G.X)@psi)-(.5-np.sqrt(5)/2))<1e-12
    print('Tapered basis, ground-state angle branch and parity-versus-number distinction passed.')

    # Periodic spin boundary equals parity-twisted fermionic boundary.
    for n in (3,4,5):
        jw=JordanWigner(n);spin=HeisenbergModel(n).full_matrix()
        for N in range(n+1):
            Hf=PauliSum(n_qubits=n)
            for i in range(n):
                j=(i+1)%n;sign=-(-1)**N if i==n-1 else 1
                hop=jw.create(i)*jw.annihilate(j)+jw.create(j)*jw.annihilate(i)
                Hf=Hf+.5*sign*hop+(jw.number(i)-.5)*(jw.number(j)-.5)
            idx=basis_indices(n,N)
            assert np.allclose(Hf.matrix()[np.ix_(idx,idx)],spin[np.ix_(idx,idx)])
    print('Spin/fermion ring boundary identity passed in every number sector for 3-5 sites.')

    # Every nonidentity string through three qubits, including Y factors.
    assert np.allclose((G.H@G.S.conj().T)@G.Y@(G.S@G.H),G.Z)
    for n in (1,2,3):
        for letters in itertools.product('IXYZ',repeat=n):
            label=''.join(letters)
            if set(label)=={'I'}:continue
            U=pauli_rotation(Circuit(n),label,.37).unitary()
            assert np.allclose(U,np.cos(.37)*np.eye(2**n)-1j*np.sin(.37)*string_matrix(label))
    for order in (1,2):
        circ=trotter_step(2*PauliSum.identity(2),.3,order)
        assert np.allclose(circ.unitary(),np.eye(4)) # known omitted phase exp(-.6j)
    rejects(lambda:trotter_step(PauliSum({'X':1j}),.1))
    rejects(lambda:trotter_step(PauliSum({'X':1}),.1,3))
    rejects(lambda:measure_group(StateVector(1),['X','Y'],100,rng))
    plusy=StateVector(1,np.array([1,1j])/np.sqrt(2))
    assert measure_group(plusy,['Y'],100,rng)['Y']==1
    print('Pauli gadgets, Y measurement, omitted identity phase and input guards passed.')

    # Direct outcome enumeration independently checks grouped covariances.
    for L,count in ((2,1),(4,2)):
        H=compact_pairing(PairingModel(L,g=1));E,psi=sector_ground_state(H,count)
        variances=[]
        for group,mean,var in measurement_variances(H,psi):
            basis=['I']*L
            for label in group:
                for q,letter in enumerate(label):
                    if letter!='I':basis[q]=letter
            B=np.array([[1.]])
            for letter in basis:B=np.kron(B,{'I':G.I,'Z':G.I,'X':G.H,'Y':G.H@G.S.conj().T}[letter])
            probs=abs(B@psi)**2
            values=[]
            for k in range(2**L):
                bits=format(k,f'0{L}b')
                values.append(sum(c*(-1)**sum(int(bits[q]) for q,l in enumerate(label) if l!='I')
                                  for label,c in H.terms.items() if label in group))
            values=np.asarray(values).real
            assert np.allclose(probs@values,mean)
            assert np.allclose(probs@(values-mean)**2,var)
            variances.append(var)
        if L==2:assert abs(sum(variances)-.30)<1e-12
        else:assert abs(E-.63554847)<1e-8
    print('Exact bit-string covariance sums and the 0.30/S two-level energy variance passed.')

    # Explicit ordered matrix product, and fixed-number UCC versus its reverse.
    parameters=np.array([.17,-.28,.31,.09]);state=np.eye(16)[:,12]
    rotations=[]
    for (i,a),t in zip(((0,2),(0,3),(1,2),(1,3)),parameters):
        sp=lambda q:PauliSum.single(4,q,'X',.5)+PauliSum.single(4,q,'Y',-.5j)
        T=sp(a)*sp(i).dagger();K=(T-T.dagger()).matrix()
        rotations.append(expm_antihermitian(t*K))
        state=rotations[-1]@state
    actual=ucc_pair_circuit(parameters).run().psi
    assert np.allclose(state,actual)
    assert abs(sum(abs(actual[k])**2 for k in basis_indices(4,2))-1)<1e-12
    reverse=np.eye(16)[:,12]
    for U in reversed(rotations):reverse=U@reverse
    assert np.linalg.norm(reverse-state)>1e-3
    print('UCC circuit equals the stated ordered product; reversing the order changes its state.')
    print('All Chapter 3 independent validation checks passed.')


if __name__=='__main__':
    run_checks()
