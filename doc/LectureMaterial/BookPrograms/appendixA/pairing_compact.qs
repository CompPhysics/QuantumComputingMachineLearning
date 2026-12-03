// ============================================================================
//  Appendix A, Sec. A.6: the pairing model with one qubit per level in Q#.
//
//  In the seniority-zero space a level is either empty, |0>, or holds a pair,
//  |1>, and the Hamiltonian is Eq. (3.jwpairingcompact),
//    H = sum_p [xi p - g/4] (I - Z_p) - (g/4) sum_{p<q} (X_p X_q + Y_p Y_q),
//  with the levels p = 0, 1, ... and xi = 1.
//
//  Loaded by qdk_pairing.py after pairing_model.qs (the one-qubit-per-orbital
//  encoding), whose imports it shares.
// ============================================================================

// --- [compact] --------------------------------------------------------------

/// exp(theta (S+_a S-_i - h.c.)), Eq. (3.pairgadget): two commuting Pauli
/// rotations.  Exp(paulis, c, qubits) applies exp(+i c P).
operation PairTransfer(theta : Double, i : Int, a : Int,
                       qs : Qubit[]) : Unit is Adj + Ctl {
    Exp([PauliY, PauliX], theta / 2.0, [qs[i], qs[a]]);
    Exp([PauliX, PauliY], -theta / 2.0, [qs[i], qs[a]]);
}

/// The reference state with the lowest nPairs levels full, then one pair
/// transfer for every entry of pairs, in the order given.
operation CompactAnsatz(thetas : Double[], pairs : (Int, Int)[], nPairs : Int,
                        qs : Qubit[]) : Unit is Adj + Ctl {
    ApplyToEachCA(X, qs[0..nPairs - 1]);
    for k in 0..Length(pairs) - 1 {
        let (i, a) = pairs[k];
        PairTransfer(thetas[k], i, a, qs);
    }
}

/// exp(-i tau H) for the compact Hamiltonian, one first-order step:
/// the Z rotations, then the XX + YY rotation of every pair of levels.
operation CompactStep(tau : Double, g : Double, qs : Qubit[]) : Unit is Adj + Ctl {
    let L = Length(qs);
    for p in 0..L - 1 {
        Rz(-2.0 * tau * (IntAsDouble(p) - g / 4.0), qs[p]);      // exp(+i tau c Z), c = p - g/4
    }
    for p in 0..L - 2 {
        for q in p + 1..L - 1 {
            Exp([PauliX, PauliX], tau * g / 4.0, [qs[p], qs[q]]);
            Exp([PauliY, PauliY], tau * g / 4.0, [qs[p], qs[q]]);
        }
    }
}

// --- [compact programs] -----------------------------------------------------

/// Simulator only: the ansatz state written to the output with DumpMachine.
operation DumpCompactAnsatz(thetas : Double[], pairs : (Int, Int)[], nPairs : Int, nLevels : Int) : Unit {
    use qs = Qubit[nLevels];
    CompactAnsatz(thetas, pairs, nPairs, qs);
    Std.Diagnostics.DumpMachine();
    ResetAll(qs);
}

/// One shot of a measurement of every qubit in the same Pauli basis.  One
/// setting gives all the strings that commute qubit by qubit with it: PauliZ
/// every Z_p, PauliX every X_p X_q, PauliY every Y_p Y_q -- three settings
/// for the whole Hamiltonian (Sec. 3.8).
operation MeasureCompactBasis(thetas : Double[], pairs : (Int, Int)[], nPairs : Int, nLevels : Int, basis : Pauli) : Result[] {
    use qs = Qubit[nLevels];
    CompactAnsatz(thetas, pairs, nPairs, qs);
    mutable outcomes = [];
    for q in qs {
        set outcomes += [Measure([basis], [q])];
    }
    ResetAll(qs);
    outcomes
}

/// The UCCD circuit on four levels, measured in the computational basis:
/// a complete program that can be compiled to QIR and sent to a device.
operation SampleCompactUCCD(thetas : Double[]) : Result[] {
    use qs = Qubit[4];
    CompactAnsatz(thetas, [(0, 2), (0, 3), (1, 2), (1, 3)], 2, qs);
    MResetEachZ(qs)
}

/// The same with all six pair transfers.
operation SampleCompactAll(thetas : Double[]) : Result[] {
    use qs = Qubit[4];
    CompactAnsatz(thetas, [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)], 2, qs);
    MResetEachZ(qs)
}
