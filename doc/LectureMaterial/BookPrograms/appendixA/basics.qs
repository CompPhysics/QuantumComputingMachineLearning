// ============================================================================
//  Appendix A, Secs. A.3-A.5 in Q#: gates, the Bell state and the two small
//  variational circuits.  Loaded by qdk_basics.py with qsharp.eval; the file
//  can also be opened and run in VS Code with the QDK extension.
//
//  Conventions: Rx, Ry, Rz(theta) = exp(-i theta P / 2) as in the notes, and
//  qubit 0 of a register is the leftmost bit of a basis-state label in the
//  state dumps of the QDK, as in the notes.
// ============================================================================
import Std.Math.*;
import Std.Measurement.*;
import Std.Diagnostics.*;

// --- [bell] -----------------------------------------------------------------

/// |00> -> (|00> + |11>)/sqrt(2).  "is Adj + Ctl" asks the compiler to
/// generate the adjoint and the controlled version of the operation.
operation PrepareBell(qs : Qubit[]) : Unit is Adj + Ctl {
    H(qs[0]);
    CNOT(qs[0], qs[1]);
}

/// A complete program: allocate two qubits, prepare the Bell state, measure
/// both qubits in the computational basis and reset them.
operation BellPair() : Result[] {
    use qs = Qubit[2];
    PrepareBell(qs);
    MResetEachZ(qs)
}

/// The same state measured in the X basis: a Hadamard gate before each
/// measurement.
operation BellPairXBasis() : Result[] {
    use qs = Qubit[2];
    PrepareBell(qs);
    ApplyToEach(H, qs);
    MResetEachZ(qs)
}

// --- [ansatz] ---------------------------------------------------------------

/// R_y(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>.
operation OneQubitAnsatz(theta : Double[], qs : Qubit[]) : Unit is Adj {
    Ry(theta[0], qs[0]);
}

/// R_y on both qubits, one CNOT, R_y on both qubits.
operation TwoQubitAnsatz(theta : Double[], qs : Qubit[]) : Unit is Adj {
    Ry(theta[0], qs[0]);
    Ry(theta[1], qs[1]);
    CNOT(qs[0], qs[1]);
    Ry(theta[2], qs[0]);
    Ry(theta[3], qs[1]);
}

// --- [state] ----------------------------------------------------------------
// For the simulator only: prepare the ansatz state and write its state vector
// to the output with DumpMachine.  Python reads the amplitudes from there.

operation DumpOneQubitAnsatz(theta : Double[]) : Unit {
    use qs = Qubit[1];
    OneQubitAnsatz(theta, qs);
    DumpMachine();
    ResetAll(qs);
}

operation DumpTwoQubitAnsatz(theta : Double[]) : Unit {
    use qs = Qubit[2];
    TwoQubitAnsatz(theta, qs);
    DumpMachine();
    ResetAll(qs);
}

// --- [measure] --------------------------------------------------------------

/// One shot of the measurement of a Pauli string on the two-qubit ansatz
/// state.  Measure(paulis, qs) is the joint measurement of the product of the
/// listed Pauli operators: Zero is the eigenvalue +1, One the eigenvalue -1.
operation MeasureTwoQubitTerm(theta : Double[], paulis : Pauli[]) : Result {
    use qs = Qubit[2];
    TwoQubitAnsatz(theta, qs);
    let outcome = Measure(paulis, qs);
    ResetAll(qs);
    outcome
}

/// The same for the one-qubit ansatz.
operation MeasureOneQubitTerm(theta : Double[], pauli : Pauli) : Result {
    use qs = Qubit[1];
    OneQubitAnsatz(theta, qs);
    let outcome = Measure([pauli], qs);
    ResetAll(qs);
    outcome
}
