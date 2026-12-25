// ============================================================================
//  Logical programs for the pairing model on blocks of the [[4,2,2]] code C4.
//
//  One Q# Qubit of this file is one C4 block.  A block carries two logical
//  qubits, which we use for the two spin states of one level p of the pairing
//  model: logical qubit 0 = (p, up), logical qubit 1 = (p, down).
//
//  The operations below have no body: they are the logical instructions of the
//  qodec built by qdk_pairing_ec.py (qdk.ec, qodec; Appendix A, Sec. A.6.7), and
//  qdk.simulation.run_qir(..., qodec=...) expands each of them into its
//  physical gadget.  The names must be those of the instruction set of the
//  qodec.  Compile with the Adaptive_RI target profile.  Written for the
//  workshop "QDK: Tools & Applications" (December 2026); only this header differs.
// ============================================================================

// --- [instructions] ---------------------------------------------------------

/// Prepare both logical qubits of a block in |0>: an empty level.
/// The result is the flag of the preparation circuit (One = reject the shot).
@Measurement()
operation prepare_z_all(block : Qubit) : Result { body intrinsic; }

/// Measure both logical qubits of a block in the Z basis (destructive):
/// the occupations (n_up, n_down) of the level.
@Measurement()
operation measure_z_all(block : Qubit) : (Result, Result) { body intrinsic; }

/// One round of stabilizer measurements on a block.
operation syndrome(block : Qubit) : Unit { body intrinsic; }

/// Logical X on both logical qubits of a block: on an empty level this is the
/// pair creation operator A^+_p.  Instruction added to the baseline qodec.
operation x_all(block : Qubit) : Unit { body intrinsic; }

// --- [programs] -------------------------------------------------------------

/// The Hartree-Fock determinant of nPairs pairs on nLevels levels, encoded
/// with one C4 block per level, followed by `rounds` rounds of stabilizer
/// measurements and the readout of all occupation numbers.
/// Returns (preparation flags, occupations n_{0,up}, n_{0,down}, n_{1,up}, ...).
operation EncodedHF(nLevels : Int, nPairs : Int, rounds : Int) : (Result[], Result[]) {
    use levels = Qubit[nLevels];
    mutable flags = [];
    for level in levels { set flags += [prepare_z_all(level)]; }
    for p in 0..nPairs - 1 { x_all(levels[p]); }
    for _ in 1..rounds { for level in levels { syndrome(level); } }
    mutable occupations = [];
    for level in levels {
        let (up, down) = measure_z_all(level);
        set occupations += [up, down];
    }
    (flags, occupations)
}
