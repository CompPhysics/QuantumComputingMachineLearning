// ============================================================================
//  The constant-pairing Hamiltonian in Q#: Jordan-Wigner blocks, the pair
//  ansatz, resolution refinement and the rodeo cycle (Appendix A, Sec. A.6;
//  the algorithms are those of chapter 7).
//
//  Conventions (those of chapters 3 and 7):
//    H = sum_p p (n_{p,up} + n_{p,dn}) - (g/2) sum_{pq} A^+_p A_q ,
//    A^+_p = a^+_{p,up} a^+_{p,dn},  level spacing xi = 1,
//    qubit 2p + sigma holds level p with spin sigma (0 = up, 1 = down),
//    so k levels use a register of 2k qubits.
//
//  The file was written for the workshop "QDK: Tools & Applications" (QuNorth
//  and Microsoft, December 2026) and is used here unchanged apart from this
//  header and the last section.  Loaded by qdk_pairing.py and
//  qdk_pairing_tools.py with qsharp.eval; it can also be opened in VS Code
//  with the QDK extension.
// ============================================================================
import Std.Math.*;
import Std.Arrays.*;
import Std.Convert.*;
import Std.Measurement.*;

// --- [hamiltonian] ----------------------------------------------------------

/// Hartree-Fock determinant: the lowest nPairs levels doubly occupied.
operation PrepareHF(nPairs : Int, qs : Qubit[]) : Unit is Adj + Ctl {
    ApplyToEachCA(X, qs[0..2 * nPairs - 1]);
}

/// exp(-i tau h_pq) with h_pq = -(g/2)(A^+_p A_q + A^+_q A_p).
/// The eight Pauli strings commute, so the block is exact.
operation PairHop(tau : Double, g : Double, p : Int, q : Int, qs : Qubit[]) : Unit is Adj + Ctl {
    let r = [qs[2 * p], qs[2 * p + 1], qs[2 * q], qs[2 * q + 1]];
    let c = tau * g / 16.0;                 // Exp(P, c, r) = exp(+i c P)
    Exp([PauliX, PauliX, PauliX, PauliX], c, r);
    Exp([PauliX, PauliX, PauliY, PauliY], -c, r);
    Exp([PauliX, PauliY, PauliX, PauliY], c, r);
    Exp([PauliX, PauliY, PauliY, PauliX], c, r);
    Exp([PauliY, PauliX, PauliX, PauliY], c, r);
    Exp([PauliY, PauliX, PauliY, PauliX], c, r);
    Exp([PauliY, PauliY, PauliX, PauliX], -c, r);
    Exp([PauliY, PauliY, PauliY, PauliY], c, r);
}

/// exp(-i tau D) with D = sum_p [ p (n_up + n_dn) - (g/2) n_up n_dn ].
/// The scalar part of D is kept, so that the controlled version is exact.
operation Diagonal(tau : Double, g : Double, qs : Qubit[]) : Unit is Adj + Ctl {
    let k = Length(qs) / 2;
    for p in 0..k - 1 {
        let cz = -0.5 * IntAsDouble(p) + g / 8.0;    // coefficient of Z on both qubits of level p
        Rz(2.0 * tau * cz, qs[2 * p]);
        Rz(2.0 * tau * cz, qs[2 * p + 1]);
        Rzz(-2.0 * tau * g / 8.0, qs[2 * p], qs[2 * p + 1]);
    }
    let scalar = IntAsDouble(k * (k - 1)) / 2.0 - IntAsDouble(k) * g / 8.0;
    Exp([PauliI], -tau * scalar, [qs[0]]);
}

/// One first-order product-formula step: D, then every pair hop.
operation FirstOrderStep(dt : Double, g : Double, qs : Qubit[]) : Unit is Adj + Ctl {
    let k = Length(qs) / 2;
    Diagonal(dt, g, qs);
    for p in 0..k - 2 { for q in p + 1..k - 1 { PairHop(dt, g, p, q, qs); } }
}

/// One second-order (symmetric) product-formula step of exp(-i H dt).
operation TrotterStep(dt : Double, g : Double, qs : Qubit[]) : Unit is Adj + Ctl {
    let k = Length(qs) / 2;
    Diagonal(dt / 2.0, g, qs);
    for p in 0..k - 2 { for q in p + 1..k - 1 { PairHop(dt / 2.0, g, p, q, qs); } }
    for p in k - 2..-1..0 { for q in k - 1..-1..p + 1 { PairHop(dt / 2.0, g, p, q, qs); } }
    Diagonal(dt / 2.0, g, qs);
}

/// exp(-i H t) with n second-order steps.
operation Evolve(t : Double, n : Int, g : Double, qs : Qubit[]) : Unit is Adj + Ctl {
    for _ in 1..n { TrotterStep(t / IntAsDouble(n), g, qs); }
}

// --- [ansatz] ---------------------------------------------------------------

/// exp(theta (A^+_a A_i - h.c.)): one pair rotation of the unitary
/// coupled-cluster ansatz, eight commuting weight-four Pauli rotations.
operation PairRotation(theta : Double, i : Int, a : Int, qs : Qubit[]) : Unit is Adj + Ctl {
    let r = [qs[2 * i], qs[2 * i + 1], qs[2 * a], qs[2 * a + 1]];
    let c = -theta / 8.0;
    Exp([PauliX, PauliX, PauliX, PauliY], c, r);
    Exp([PauliX, PauliX, PauliY, PauliX], c, r);
    Exp([PauliX, PauliY, PauliX, PauliX], -c, r);
    Exp([PauliX, PauliY, PauliY, PauliY], c, r);
    Exp([PauliY, PauliX, PauliX, PauliX], -c, r);
    Exp([PauliY, PauliX, PauliY, PauliY], c, r);
    Exp([PauliY, PauliY, PauliX, PauliY], -c, r);
    Exp([PauliY, PauliY, PauliY, PauliX], -c, r);
}

/// The pair ansatz: every occupied-pair -> virtual-pair rotation applied to
/// the Hartree-Fock determinant (four parameters for two pairs on four levels).
operation PairAnsatz(thetas : Double[], nPairs : Int, qs : Qubit[]) : Unit is Adj + Ctl {
    let k = Length(qs) / 2;
    PrepareHF(nPairs, qs);
    for i in 0..nPairs - 1 {
        for a in nPairs..k - 1 {
            PairRotation(thetas[i * (k - nPairs) + a - nPairs], i, a, qs);
        }
    }
}

// --- [refinement] -----------------------------------------------------------

/// The embedded coarse term of the refinement path for a filled coarse space,
/// exp(-i tau P(H_low - mu)P^+) = exp(+i tau muBuf) on the states in which
/// all appended qubits are empty.  Library compilation: a multi-controlled
/// phase gate.
operation CoarseTerm(tau : Double, muBuf : Double, appended : Qubit[]) : Unit is Adj + Ctl {
    within { ApplyToEachCA(X, appended); }
    apply { Controlled R1(Most(appended), (tau * muBuf, Tail(appended))); }
}

/// The same phase, exp(i phi |0...0><0...0|), as a phase polynomial: 2^n - 1
/// Z-parity rotations ordered along a Gray code, 2^n - 2 CNOTs (14 for n = 4)
/// and no auxiliary qubit.  The global phase exp(i phi / 2^n) is dropped.
operation PhaseOnAllZero(phi : Double, qs : Qubit[]) : Unit is Adj {
    let n = Length(qs);
    let theta = -2.0 * phi / IntAsDouble(2^n);
    for t in 0..n - 1 {
        Rz(theta, qs[t]);
        for j in 1..2^t - 1 {
            CNOT(qs[TrailingZeroCountI(j)], qs[t]);
            Rz(theta, qs[t]);
        }
        if t > 0 { CNOT(qs[t - 1], qs[t]); }
    }
}

/// Resolution refinement kLow -> k from the filled coarse determinant:
/// nSteps second-order steps along
///   H(s) = cos^2(pi s/2) P(H_low - mu)P^+ + sin^2(pi s/2) (H_high - mu),
/// with s at the midpoint of each step.  The scalar -mu is a global phase.
operation Refine(T : Double, nSteps : Int, muBuf : Double, g : Double, kLow : Int, qs : Qubit[]) : Unit {
    let k = Length(qs) / 2;
    let dt = T / IntAsDouble(nSteps);
    let appended = qs[2 * kLow...];
    for m in 0..nSteps - 1 {
        let s = (IntAsDouble(m) + 0.5) / IntAsDouble(nSteps);
        let c2 = Cos(PI() * s / 2.0)^2.0;
        let s2 = Sin(PI() * s / 2.0)^2.0;
        PhaseOnAllZero(c2 * dt / 2.0 * muBuf, appended);
        Diagonal(s2 * dt / 2.0, g, qs);
        for p in 0..k - 2 { for q in p + 1..k - 1 { PairHop(s2 * dt / 2.0, g, p, q, qs); } }
        for p in k - 2..-1..0 { for q in k - 1..-1..p + 1 { PairHop(s2 * dt / 2.0, g, p, q, qs); } }
        Diagonal(s2 * dt / 2.0, g, qs);
        PhaseOnAllZero(c2 * dt / 2.0 * muBuf, appended);
    }
}

// --- [rodeo] ----------------------------------------------------------------

/// The unitary part of one rodeo cycle: Hadamard, controlled exp(-i H t)
/// with a fixed maximal step dtMax, phase E t on the ancilla, Hadamard.
operation RodeoUnitary(t : Double, E : Double, dtMax : Double, g : Double, anc : Qubit, qs : Qubit[]) : Unit {
    let n = MaxI(1, Ceiling(AbsD(t) / dtMax));
    H(anc);
    Controlled Evolve([anc], (t, n, g, qs));
    R1(E * t, anc);
    H(anc);
}

/// One rodeo cycle: the ancilla is measured mid-circuit, reset and reused.
/// Result Zero applies the filter (1 + exp(i E t) exp(-i H t)) / 2.
operation RodeoCycle(t : Double, E : Double, dtMax : Double, g : Double, anc : Qubit, qs : Qubit[]) : Result {
    RodeoUnitary(t, E, dtMax, g, anc, qs);
    MResetZ(anc)
}

// --- [programs] -------------------------------------------------------------
// Complete programs: they allocate their own qubits, so they can be run with
// shots, compiled to QIR, drawn, and handed to the resource estimator.

/// The pair ansatz, measured in the computational basis.
operation SampleAnsatz(thetas : Double[]) : Result[] {
    use qs = Qubit[8];
    PairAnsatz(thetas, 2, qs);
    MResetEachZ(qs)
}

/// The Hartree-Fock determinant on eight physical qubits, with an explicit
/// reset: the unencoded reference of the error-detection experiment.
operation SampleHF() : Result[] {
    use qs = Qubit[8];
    ResetAll(qs);
    PrepareHF(2, qs);
    MResetEachZ(qs)
}

/// Rodeo cycles applied to the Hartree-Fock determinant.
operation HFAndFilter(times : Double[], E : Double, dtMax : Double, g : Double) : Result[] {
    use qs = Qubit[8];
    use anc = Qubit();
    PrepareHF(2, qs);
    mutable outcomes = [];
    for t in times { set outcomes += [RodeoCycle(t, E, dtMax, g, anc, qs)]; }
    ResetAll(qs);
    outcomes
}

/// Pair ansatz, then rodeo cycles; returns (ancilla outcomes, final register).
operation AnsatzAndFilter(thetas : Double[], times : Double[], E : Double, dtMax : Double, g : Double) : (Result[], Result[]) {
    use qs = Qubit[8];
    use anc = Qubit();
    PairAnsatz(thetas, 2, qs);
    mutable outcomes = [];
    for t in times { set outcomes += [RodeoCycle(t, E, dtMax, g, anc, qs)]; }
    (outcomes, MResetEachZ(qs))
}

/// The pipeline of the paper: refinement 2 -> 4, then rodeo cycles.
operation RefineAndFilter(T : Double, nSteps : Int, muBuf : Double, times : Double[], E : Double, dtMax : Double, g : Double) : Result[] {
    use qs = Qubit[8];
    use anc = Qubit();
    PrepareHF(2, qs);
    Refine(T, nSteps, muBuf, g, 2, qs);
    mutable outcomes = [];
    for t in times { set outcomes += [RodeoCycle(t, E, dtMax, g, anc, qs)]; }
    ResetAll(qs);
    outcomes
}

// Small programs used only to count gates in the compiled QIR.
operation CountFirstOrderStep() : Result[] {
    use qs = Qubit[8];
    FirstOrderStep(0.25, 1.0, qs);
    MResetEachZ(qs)
}
operation CountControlledStep() : Result[] {
    use qs = Qubit[8];
    use c = Qubit();
    Controlled FirstOrderStep([c], (0.25, 1.0, qs));
    MResetEachZ(qs + [c])
}
operation CountCoarseGray() : Result[] {
    use qs = Qubit[4];
    PhaseOnAllZero(0.1, qs);
    MResetEachZ(qs)
}
operation CountCoarseControlled() : Result[] {
    use qs = Qubit[4];
    CoarseTerm(0.1, 1.0, qs);
    MResetEachZ(qs)
}
operation CountRefine(T : Double, nSteps : Int) : Result[] {
    use qs = Qubit[8];
    PrepareHF(2, qs);
    Refine(T, nSteps, 0.6, 1.0, 2, qs);
    MResetEachZ(qs)
}

// --- [book] -----------------------------------------------------------------
// Additions for Appendix A: a pair ansatz with a free list of pair transfers
// and state dumps for the variational loop of qdk_pairing.py.

/// The Hartree-Fock determinant followed by one pair rotation for every entry
/// of `pairs`, in the order given (PairAnsatz is the special case of all
/// occupied -> virtual pairs).
operation PairLadder(thetas : Double[], pairs : (Int, Int)[], nPairs : Int, qs : Qubit[]) : Unit is Adj + Ctl {
    PrepareHF(nPairs, qs);
    for j in 0..Length(pairs) - 1 {
        let (i, a) = pairs[j];
        PairRotation(thetas[j], i, a, qs);
    }
}

/// Simulator only: the ansatz state written to the output with DumpMachine.
operation DumpPairLadder(thetas : Double[], pairs : (Int, Int)[], nPairs : Int, nLevels : Int) : Unit {
    use qs = Qubit[2 * nLevels];
    PairLadder(thetas, pairs, nPairs, qs);
    Std.Diagnostics.DumpMachine();
    ResetAll(qs);
}

/// All six pair transfers on four levels, measured: a complete program.
operation SampleAllTransfers(thetas : Double[]) : Result[] {
    use qs = Qubit[8];
    PairLadder(thetas, [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)], 2, qs);
    MResetEachZ(qs)
}

/// Simulator only: the state after resolution refinement 2 -> 4 levels.
operation DumpRefine(T : Double, nSteps : Int, muBuf : Double, g : Double) : Unit {
    use qs = Qubit[8];
    PrepareHF(2, qs);
    Refine(T, nSteps, muBuf, g, 2, qs);
    Std.Diagnostics.DumpMachine();
    ResetAll(qs);
}

/// Simulator only: rodeo cycles with deferred measurement.  Every cycle gets
/// its own ancilla and nothing is measured; the amplitudes with all ancillas
/// in |0> are the accepted branch, and their norm is the acceptance.
/// With refine = true the input is the refined state, otherwise the
/// Hartree-Fock determinant.
operation DumpRodeo(refine : Bool, T : Double, nSteps : Int, muBuf : Double,
                    times : Double[], E : Double, dtMax : Double, g : Double) : Unit {
    use qs = Qubit[8];
    use anc = Qubit[Length(times)];
    PrepareHF(2, qs);
    if refine { Refine(T, nSteps, muBuf, g, 2, qs); }
    for j in 0..Length(times) - 1 {
        RodeoUnitary(times[j], E, dtMax, g, anc[j], qs);
    }
    Std.Diagnostics.DumpMachine();
    ResetAll(qs + anc);
}
