"""Independent numerical checks for Chapter 7. Run with NumPy; no pytest required.

Tests use analytic small matrices, quadrature, fermionic minors, finite differences,
and convergence comparisons. They do not certify scalability or noisy hardware.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import unittest
import numpy as np
from numpy.testing import assert_allclose
from refinement import Prolongation, ResolutionRefinement, pairing_refinement
from rodeo import RodeoFilter, infidelity_bound
from uccsd_sector import UCCSDSector
from filters_compared import PhaseEstimationFilter, dirichlet_amplitude
from trotter_pipeline import PairingSplit
from gate_budget import second_order, uccsd_counts, uccsd_weights
from nucleation import (IsingNucleation, even_sector_matrix, even_states, hadamard_all, chain_modes,
                        chain_sector_gap, adiabatic_time_bound, trotter_step_bound)
from nucleation_compared import GaussianChain, all_at_once, pairing_growth
from optimized_nucleation import LayeredAnsatz, bond_diagonals
from optimize import numerical_gradient
from fockspace import SlaterBasis
from matrixfunctions import expm_hermitian


class RodeoChecks(unittest.TestCase):
    def test_complex_circuit_and_completeness(self):
        H = np.array([[1, 1j], [-1j, -0.4]])
        psi = np.array([1, 2j])/np.sqrt(5)
        rf = RodeoFilter(H)
        branches = rf.cycle_ancilla(psi, -0.7, 0.3)
        phi, p = rf.cycle(psi, -0.7, 0.3)
        assert_allclose(phi, branches[0][0], atol=1e-14)
        self.assertAlmostEqual(sum(b[1] for b in branches), 1)
        self.assertAlmostEqual(p, branches[0][1])

    def test_identity_shift_requires_ancilla_compensation(self):
        H = np.diag([0., 1.]); psi = np.ones(2)/np.sqrt(2)
        a, pa = RodeoFilter(H).cycle(psi, .9, 0.)
        b, pb = RodeoFilter(H+2*np.eye(2)).cycle(psi, .9, 2.)
        assert_allclose(a,b,atol=1e-14); self.assertAlmostEqual(pa,pb)
        _, pc = RodeoFilter(H+2*np.eye(2)).cycle(psi,.9,0.)
        self.assertGreater(abs(pa-pc), .1)

    def test_gaussian_accepted_ensemble_by_quadrature(self):
        H = np.diag([0., .8]); psi=np.sqrt([.3,.7]); sigma=1.1
        rf=RodeoFilter(H,sigma=sigma)
        nodes, weights=np.polynomial.hermite.hermgauss(60)
        rho=np.outer(psi,psi)
        expected_inf, expected_p=rf.expected(psi,0.,4)
        for k in range(4):
            new=np.zeros((2,2),complex)
            for x,w in zip(nodes,weights):
                t=np.sqrt(2)*sigma*x
                K=(np.eye(2)+np.diag(np.exp(-1j*np.diag(H)*t)))/2
                new += w/np.sqrt(np.pi)*(K@rho@K.conj().T)
            rho=new
            self.assertAlmostEqual(np.trace(rho).real, expected_p[k], places=13)
            self.assertAlmostEqual((rho[1,1]/np.trace(rho)).real,expected_inf[k],places=13)

    def test_degenerate_eigenspace_not_one_eigenvector(self):
        rf=RodeoFilter(np.diag([0.,0.,2.]))
        psi=np.sqrt([.2,.3,.5]); inf,acc=rf.expected(psi,0.,20)
        self.assertLess(inf[-1],1e-6); self.assertAlmostEqual(acc[-1],.5,places=5)
        deg=RodeoFilter(np.zeros((2,2)))
        inf,acc=deg.expected(np.ones(2)/np.sqrt(2),0.,3)
        assert_allclose(inf,0); assert_allclose(acc,1)

    def test_detuning_and_wrong_nearest_level(self):
        rf=RodeoFilter(np.diag([0.,1.]), sigma=2)
        psi=np.sqrt([.8,.2])
        inf,acc=rf.expected(psi,.2,200,target_energy=0.)
        self.assertLess(inf[-1],1e-10);self.assertLess(acc[-1],1e-3)
        inf,_=rf.expected(psi,.8,100,target_energy=0.)
        self.assertGreater(inf[-1],.999)
        inf,_=rf.expected(psi,.5,100,target_energy=0.)
        assert_allclose(inf,.2,atol=1e-14)

    def test_zero_width_no_overlap_zero_cycles(self):
        rf=RodeoFilter(np.diag([0.,1.]),sigma=0)
        inf,acc=rf.expected(np.sqrt([.2,.8]),0.,5)
        assert_allclose(inf,.8);assert_allclose(acc,1)
        inf,acc=RodeoFilter(np.diag([0.,1.])).expected(np.array([0.,1.]),0.,10000)
        assert_allclose(inf,1);self.assertTrue(np.all(np.isfinite(inf)))
        self.assertEqual(rf.expected(np.array([1.,0.]),0.,0)[0].size,0)
        self.assertEqual(rf.expected_cost(np.array([1.,0.]),0.,0,3),3)

    def test_custom_evolution_and_impossible_branch(self):
        rf=RodeoFilter(np.diag([0.,1.]),evolution=lambda t:-np.eye(2))
        phi,p=rf.cycle(np.array([1.,0.]),1.,0.)
        self.assertEqual(p,0);assert_allclose(phi,0)
        self.assertEqual(rf.all_zero_probability(np.array([1.,0.]),[1.],0.),0)
        with self.assertRaises(ValueError):rf.expected(np.array([1.,0.]),0.,3)
        inf,acc=rf.prepare(np.array([1.,0.]),0.,3,np.array([1.,0.]),n_sets=2)
        assert_allclose(acc,0);self.assertTrue(np.all(np.isnan(inf)))

    def test_high_acceptance_is_not_certification(self):
        psi=np.sqrt([.1,.9])
        bad=RodeoFilter(np.diag([0.,1.]),evolution=lambda t:np.eye(2))
        inf,acc=bad.prepare(psi,0.,4,np.array([1.,0.]),n_sets=3)
        assert_allclose(acc,1);assert_allclose(inf,.9)

    def test_bound_and_restart_against_sampled_attempts(self):
        rng=np.random.default_rng(88); p=.35;sigma=1.2;M=5;prep=2.
        rf=RodeoFilter(np.diag([0.,1.]),sigma=sigma)
        inf,acc=rf.expected(np.sqrt([p,1-p]),0.,M)
        self.assertTrue(np.all(inf<=infidelity_bound(p,np.arange(1,M+1),sigma)))
        # Sample actual attempts. Bayesian update of eigenstate populations gives
        # conditional ancilla probabilities independently of the implementation.
        n=100000;weight=np.full(n,p);live=np.ones(n,bool);cost=np.full(n,prep)
        for _ in range(M):
            times=rng.normal(0,sigma,n);q=weight+(1-weight)*np.cos(times/2)**2
            cost += live*np.abs(times)
            live &= rng.random(n)<q
            weight=np.divide(weight,q)
        sampled=cost.sum()/live.sum()
        theory=rf.expected_cost(np.sqrt([p,1-p]),0.,M,prep)
        self.assertLess(abs(sampled/theory-1),.015)

    def test_invalid_physical_inputs(self):
        for H in (np.ones((2,3)),np.array([[0,1],[0,0]])):
            with self.assertRaises(ValueError):RodeoFilter(H)
        with self.assertRaises(ValueError):RodeoFilter(np.eye(2),sigma=-1)
        with self.assertRaises(ValueError):RodeoFilter(np.eye(2)).expected(np.ones(2),0.,2)


class RefinementChecks(unittest.TestCase):
    def test_fermionic_swap_sign_and_complex_isometry(self):
        b=SlaterBasis(3,2)
        P=Prolongation.embedding(b,b,[1,0,2])
        assert_allclose(P(b.vector([0,1])),-b.vector([0,1]))
        W=np.linalg.qr(np.random.default_rng(3).normal(size=(5,3))+1j*np.random.default_rng(4).normal(size=(5,3)))[0]
        P=Prolongation.orbital(b,SlaterBasis(5,2),W)
        assert_allclose(P.matrix.conj().T@P.matrix,np.eye(3),atol=1e-13)

    def test_initial_gap_is_not_always_buffer(self):
        rr=ResolutionRefinement(np.diag([0.,.2]),np.diag([0.,.2,1.]),np.eye(3)[:,:2],buffer=.6)
        w=np.linalg.eigvalsh(rr.path_hamiltonian(0))
        self.assertAlmostEqual(w[1]-w[0],.2)

    def test_equal_endpoint_spectra_can_cross(self):
        rr=ResolutionRefinement(np.diag([-1.,1.]),np.diag([1.,-1.]),np.eye(2))
        self.assertLess(rr.min_gap(),1e-12)
        self.assertLess(rr.overlap(rr.evolve(10,40)),1e-12)

    def test_fine_identity_shift_changes_only_phase(self):
        lo=np.diag([0.,1.]);hi=np.array([[0,.2,0],[.2,1,.1],[0,.1,2.]])
        P=np.linalg.qr(np.array([[1.,0],[0,1],[.2,.1]]))[0]
        a=ResolutionRefinement(lo,hi,P);b=ResolutionRefinement(lo,hi,P,match_energy=True)
        self.assertAlmostEqual(a.min_gap(),b.min_gap(),places=12)
        self.assertAlmostEqual(abs(np.vdot(a.evolve(5,80),b.evolve(5,80)))**2,1,places=11)

    def test_approximate_coarse_state_is_not_purified(self):
        psi=np.sqrt([.8,.2]);H=np.diag([0.,1.])
        rr=ResolutionRefinement(H,H,np.eye(2),psi_low=psi)
        self.assertGreater(rr.initial_residual,.1)
        self.assertAlmostEqual(rr.overlap(rr.evolve(30)),.8,places=12)

    def test_pairing_midpoint_convergence(self):
        rr=pairing_refinement(2,4,4)
        results=[rr.evolve(30,n) for n in (160,320,640)]
        overlaps=[rr.overlap(x) for x in results]
        print('\nPairing T=30 midpoint overlaps (160,320,640):',overlaps)
        self.assertLess(abs(overlaps[0]-overlaps[2]),5e-6)
        self.assertLess(abs(overlaps[1]-overlaps[2]),abs(overlaps[0]-overlaps[2]))
        assert_allclose(rr.P.conj().T@rr.H_high@rr.P,rr.H_low,atol=1e-13)

    def test_ground_space_and_truncated_confirmation(self):
        rr=ResolutionRefinement(np.diag([0.,0.,1.]),np.diag([0.,0.,1.]),np.eye(3),psi_low=np.array([0.,1.,0.]))
        self.assertAlmostEqual(rr.overlap(rr.evolve(2,10)),1)
        self.assertEqual(rr.time_to_overlap(Ts=np.array([0,1,2]),confirm=3),np.inf)
        self.assertEqual(rr.time_to_overlap(Ts=np.array([0,1,2,3]),confirm=3),0)

    def test_invalid_prolongation(self):
        with self.assertRaises(ValueError):Prolongation(np.ones((3,2)))
        b=SlaterBasis(2,1)
        with self.assertRaises(ValueError):Prolongation.embedding(b,b,[0,0])
        with self.assertRaises(ValueError):Prolongation.orbital(b,b,2*np.eye(2))


class SolverAndCompilationChecks(unittest.TestCase):
    def test_complex_hamiltonian_gradient(self):
        basis=SlaterBasis(4,2);rng=np.random.default_rng(19)
        A=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6));H=A+A.conj().T
        sol=UCCSDSector(basis,H);theta=rng.normal(size=len(sol.pool))*.3
        num=np.array([(sol.energy(theta+1e-6*e)-sol.energy(theta-1e-6*e))/2e-6 for e in np.eye(len(theta))])
        assert_allclose(sol.gradient(theta),num,atol=2e-9)
        self.assertAlmostEqual(np.linalg.norm(sol.state(theta)),1)
        with self.assertRaises(ValueError):sol.state(theta[:-1])

    def test_qpe_dirichlet_and_degenerate_filter(self):
        phi=.3;m=4;k=5
        analytic=(1-np.exp(2j*np.pi*(phi-k/2**m)*2**m))/(1-np.exp(2j*np.pi*(phi-k/2**m)))/2**m
        assert_allclose(dirichlet_amplitude(phi,m,k),analytic,atol=1e-14)
        qpe=PhaseEstimationFilter(np.diag([0.,0.,2.]))
        inf,p,E,t=qpe.filter(np.sqrt([.2,.3,.5]),4)
        k=int(np.round(qpe.phi[0]*16))%16
        weights=np.abs(dirichlet_amplitude(qpe.phi,4,k))**2
        self.assertAlmostEqual(inf,weights[2]/(weights[0]+weights[2]),places=13)
        self.assertAlmostEqual(p,.5*(weights[0]+weights[2]),places=13)

    def test_symmetric_formula_unitarity_inverse_and_order(self):
        split=PairingSplit(3,N=2)
        exact=expm_hermitian(split.H,-1j)
        errors=[]
        for n in (4,8,16):
            U=split.step(1/n,2)
            assert_allclose(U.conj().T@U,np.eye(len(U)),atol=1e-13)
            assert_allclose(split.step(-1/n,2),U.conj().T,atol=1e-13)
            errors.append(np.linalg.norm(np.linalg.matrix_power(U,n)-exact,2))
        self.assertGreater(errors[0]/errors[1],3.8);self.assertGreater(errors[1]/errors[2],3.8)

    def test_variable_steps_do_not_share_effective_hamiltonian(self):
        split=PairingSplit(3,N=2);evolve=split.evolution(.5)
        U,V=evolve(.7),evolve(1.1)
        comm=np.linalg.norm(U@V-V@U)
        print('Variable-step evolution commutator norm:',comm)
        self.assertGreater(comm,1e-4)
        self.assertGreater(np.linalg.norm(evolve(.7+1.1)-U@V),1e-4)

    def test_gate_budget_endpoints_and_pruned_ansatz(self):
        self.assertEqual(uccsd_weights(4), {3: 4, 4: 72, 5: 8, 6: 64, 7: 4, 8: 8})
        self.assertEqual(uccsd_counts(4),(26,160,1312))
        self.assertEqual(uccsd_counts(4,pairs_only=True),(4,32,192))
        # Count D/2, hop/2,...,hop,...,hop/2,D/2 explicitly for one step.
        J,hop,D=6,48,8
        one=2*D+(2*J-1)*hop
        self.assertEqual(one,second_order(J,hop,D)+D)
        n=80;coarse=34
        self.assertEqual(n*second_order(J,hop,D+coarse)+(D+coarse),45642)

class NucleationChecks(unittest.TestCase):
    def test_sector_matrix_and_free_fermion_modes(self):
        n, h, cs = 6, 0.7, [0.4, 1.0, 0.9, 1.1, 0.2]
        bonds = [(i, i+1) for i in range(n-1)]
        Z, X, I = np.diag([1., -1.]), np.array([[0., 1.], [1., 0.]]), np.eye(2)
        op = lambda P, q: np.kron(np.kron(np.eye(2**q), P), np.eye(2**(n-q-1)))
        H = -sum(c*op(Z, i)@op(Z, i+1) for i, c in enumerate(cs)) - h*sum(op(X, q) for q in range(n))
        parity = np.linalg.multi_dot([op(X, q) for q in range(n)])
        w, V = np.linalg.eigh(H + 50*(np.eye(2**n) - parity))            # the even sector lies lowest
        ws = np.linalg.eigvalsh(even_sector_matrix(n, bonds, cs, h)[0])
        assert_allclose(ws, w[:2**(n-1)], atol=1e-10)
        lam = chain_modes(cs, h)
        self.assertAlmostEqual(-0.5*lam.sum(), ws[0], places=10)
        self.assertAlmostEqual(chain_sector_gap(cs, h), ws[1]-ws[0], places=10)

    def test_seed_parity_and_stage_bookkeeping(self):
        lat = IsingNucleation.chain(6, J=1.0, h=0.5)
        self.assertEqual(lat.stages, [[2, 3], [1, 4], [0, 5]])
        self.assertEqual(lat.edges(2), [(0, 1), (4, 5)])
        self.assertEqual(lat.bulk(2), [(1, 2), (2, 3), (3, 4)])
        self.assertEqual(lat.cnots(10), 2*10*(3+5))
        seed = lat.seed_state()
        H2 = -np.kron(np.diag([1., -1.]), np.diag([1., -1.])) - 0.5*(np.kron([[0, 1], [1, 0]], np.eye(2)) + np.kron(np.eye(2), [[0, 1], [1, 0]]))
        self.assertAlmostEqual(seed @ H2 @ seed, -np.sqrt(2.0), places=12)
        psi = lat.grow(3.0, 30)
        odd = np.delete(hadamard_all(psi, 6), even_states(6))
        self.assertLess(np.sum(abs(odd)**2), 1e-24)
        self.assertAlmostEqual(np.vdot(psi, psi).real, 1.0, places=12)

    def test_symmetric_formula_is_first_order_between_half_layers(self):
        lat = IsingNucleation.chain(4, J=1.0, h=0.5)
        T, N = 3.0, 6
        seed = lat.seed_state().astype(complex)
        a = lat.grow_stage(lat._x_layer(seed, T/N/2), 1, T, N, order=1)
        a = lat._x_layer(a, -T/N/2)
        b = lat.grow_stage(seed, 1, T, N, order=2)
        self.assertAlmostEqual(abs(np.vdot(a, b)), 1.0, places=12)

    def test_adiabatic_limit_and_gaussian_form(self):
        lat = IsingNucleation.chain(6, J=1.0, h=0.5)
        self.assertGreater(lat.overlap(lat.continuum(40.0)), 0.9999)
        for case, T in ((lat, 6.0), (all_at_once(6), 9.0)):
            sv = 1 - abs(np.vdot(lat.target(), case.grow(T, int(T/0.05), order=2)))**2
            self.assertAlmostEqual(sv, GaussianChain(case).grow(T, 0.05), places=9)
        self.assertAlmostEqual(GaussianChain(lat).gap(2, 0.3), lat.sector_gap(2, 0.3), places=10)

    def test_sufficient_conditions(self):
        gap, eps = 1.2, 1e-3
        self.assertAlmostEqual(adiabatic_time_bound(eps, gap), (2*np.pi/gap**2 + 3.5*np.pi**2/gap**3)/np.sqrt(eps))
        self.assertAlmostEqual(trotter_step_bound(0.1, 7.0, 11, J=1.0, h=0.5), (np.pi*7/4 + 2*0.5*11*49)/0.1)

    def test_pairing_growth_starts_from_the_prolonged_state(self):
        basis, H0, H1 = pairing_growth(2, 4, 4)
        rr = pairing_refinement(2, 4, 4)
        assert_allclose(H1, rr.H_high, atol=1e-12)
        w, V = np.linalg.eigh(H0)
        self.assertAlmostEqual(abs(V[:, 0] @ rr.phi0), 1.0, places=10)
        self.assertGreater(w[1]-w[0], rr.min_gap())

    def test_layered_ansatz_gradient(self):
        lat = IsingNucleation.chain(6, J=1.0, h=0.5)
        zz = bond_diagonals(lat)
        gens = [sum(zz[b] for b in lat.bulk(2)), sum(zz[b] for b in lat.edges(2))]
        ans = LayeredAnsatz(6, lat.product_start(), [gens, gens], 0.5)
        Hd = -sum(zz.values())
        x = np.array([0.3, -0.2, 0.4, 0.1, 0.5, 0.25])
        assert_allclose(ans.gradient(x, Hd), numerical_gradient(lambda y: ans.energy(y, Hd), x), atol=1e-6)
        psi = ans.state(x)
        ref = psi.reshape((2,)*6)
        ref = sum(np.flip(ref, axis=q) for q in range(6)).reshape(-1)
        assert_allclose(ans.x_sum(psi), ref, atol=1e-12)


if __name__=='__main__':
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (RodeoChecks, RefinementChecks, SolverAndCompilationChecks, NucleationChecks))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError('Chapter 7 validation failed')
