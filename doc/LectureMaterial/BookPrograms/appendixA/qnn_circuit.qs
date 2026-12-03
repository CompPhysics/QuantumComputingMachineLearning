// ---------------------------------------------------------------------------
//  Appendix A, Sec. A.7 in Q#: the quantum neural network of chapter 11,
//
//      |psi(x, theta)> = W_L(theta_L) S(x) ... W_1(theta_1) S(x) |0...0>,
//      f(x; theta) = <psi| Z_{n-1} |psi>,                      Eq. (11-model)
//
//  with the angle encoding S(x) = prod_q Ry(phi_q) repeated before every
//  layer and the layers W_l = [CNOT ladder] prod_q Rz(theta^z_lq) Ry(theta^y_lq).
//  The trainable angles arrive as one array in the order of chapter11/qnn.py:
//  layer, then axis (y before z), then qubit, theta[2 n l + n r + q].
//  Loaded by qdk_qnn.py; qubit 0 is the leftmost bit of the state dumps.
// ---------------------------------------------------------------------------
import Std.Diagnostics.DumpMachine;

/// The circuit of Fig. 11-circuit on the register qs.  The number of layers
/// follows from the length of theta, 2 n L.
operation QnnCircuit(phi : Double[], theta : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
    let n = Length(qs);
    let nLayers = Length(theta) / (2 * n);
    for l in 0..nLayers - 1 {
        for q in 0..n - 1 {
            Ry(phi[q], qs[q]);                       // S(x): the data
        }
        for q in 0..n - 1 {
            Ry(theta[2 * n * l + q], qs[q]);         // W_l: the trainable rotations
            Rz(theta[2 * n * l + n + q], qs[q]);
        }
        for q in 0..n - 2 {
            CNOT(qs[q], qs[q + 1]);                  // and the entangling ladder
        }
    }
}

/// One shot of the model: measure Z on the last qubit.  Zero counts as +1.
/// MResetZ measures and resets in one step; with M followed by a reset the
/// compiler for hardware without mid-circuit measurement adds a qubit and a CNOT.
operation MeasureQnn(phi : Double[], theta : Double[], n : Int) : Result {
    use qs = Qubit[n];
    QnnCircuit(phi, theta, qs);
    let r = MResetZ(qs[n - 1]);
    ResetAll(qs);
    r
}

/// The exact states of a whole batch for the simulator: one DumpMachine per
/// parameter set and data point, in that order.  A training step is a single
/// call from Python.
operation DumpQnn(phis : Double[][], thetas : Double[][], n : Int) : Unit {
    for theta in thetas {
        for phi in phis {
            use qs = Qubit[n];
            QnnCircuit(phi, theta, qs);
            DumpMachine();
            ResetAll(qs);
        }
    }
}

/// The model for one data point and two layers on two qubits with every
/// angle fixed, for circuit diagrams, QIR and submission to a target.
operation QnnExample() : Result {
    MeasureQnn([0.6, 1.9], [0.3, -1.2, 0.8, 2.1, -0.5, 1.4, 0.2, -0.9], 2)
}
