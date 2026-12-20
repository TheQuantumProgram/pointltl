"""Four-qubit GHZ preparation, classical feedback and repeated measurement."""

from numbers import Integral

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from pointltl import (
    Always, And, At, Atom, Eventually, Next, Specification, Until,
    evaluate_all, inject, point,
)


# Qiskit places qubit 0 at the right of the ket |q1 q2 q3 q4>.
q1, q2, q3, q4 = 3, 2, 1, 0
# The two classical registers start at zero. Only b controls the loop.
m, b = 0, 1


def _prepare_and_correct():
    qc = QuantumCircuit(QuantumRegister(4, "q"), ClassicalRegister(1, "m"),
                        ClassicalRegister(1, "b"))

    qc.h(q1)
    qc.cx(q1, q2)
    qc.cx(q2, q3)
    qc.cx(q3, q4)
    point(qc, "l1")

    qc.measure(q1, m)
    point(qc, "l2")
    with qc.if_test((qc.clbits[m], 1)):
        qc.x(q2)
    point(qc, "l3")
    return qc


def _round(qc):
    # Use q4 as a quantum control before reading its value into b.
    qc.h(q4)
    qc.cx(q4, q2)
    qc.cx(q4, q3)
    qc.measure(q4, b)


def unbounded_circuit():
    """Construct the Qiskit program with a native loop until b is one."""
    qc = _prepare_and_correct()
    with qc.while_loop((qc.clbits[b], 0)):
        _round(qc)
    return qc


def circuit(rounds=2):
    """Unfold a finite number of rounds, retaining branches that already exited."""
    if isinstance(rounds, bool) or not isinstance(rounds, Integral) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    qc = _prepare_and_correct()
    for j in range(1, rounds + 1):
        with qc.if_test((qc.clbits[b], 0)):
            _round(qc)
        point(qc, f"l{3+j}")
    return qc


# A checks agreement of all four Z outcomes. It is insensitive to the GHZ phase.
A = Atom("A", "=", 1, qubits=(q4, q3, q2, q1), effect=np.diag([1] + [0]*14 + [1]))
E0, E1 = np.diag([1, 0]), np.diag([0, 1])
B00 = Atom("B00", "=", 1/2, when={m: 0}, qubits=(q2,), effect=E0)
B11 = Atom("B11", "=", 1/2, when={m: 1}, qubits=(q2,), effect=E1)
B10 = Atom("B10", "=", 1/2, when={m: 1}, qubits=(q2,), effect=E0)
R = Atom("R", "=", 1, qubits=(q2,), effect=E0)
# C excludes both ways in which the measured bit b and qubit q2 can disagree.
C01 = Atom("C01", "=", 0, when={b: 0}, qubits=(q2,), effect=E1)
C10 = Atom("C10", "=", 0, when={b: 1}, qubits=(q2,), effect=E0)
C = And(C01, C10)
S = Atom("S", ">=", 3/4, when={b: 1})


def properties():
    """The nine properties on the prefix ending at the second round."""
    return {
        "@l1: A": At("l1", A),
        "[l2,l3]: G B00": Specification(("l2", "l3"), Always(B00)),
        "[l2,l3]: B11 AND X B10": Specification(("l2", "l3"), And(B11, Next(B10))),
        "[l1,l3]: A U R": Specification(("l1", "l3"), Until(A, R)),
        "[l3,l5]: G R": Specification(("l3", "l5"), Always(R)),
        "[l3,l5]: G C": Specification(("l3", "l5"), Always(C)),
        "[l3,l4]: F S": Specification(("l3", "l4"), Eventually(S)),
        "[l3,l5]: F S": Specification(("l3", "l5"), Eventually(S)),
        "[l3,l5]: R U S": Specification(("l3", "l5"), Until(R, S)),
    }


def main():
    qc = circuit(rounds=2)
    checks = properties()
    for prop in checks.values():
        inject(qc, prop)
    for label, result in zip(checks, evaluate_all(qc), strict=True):
        detail = ""
        if result.witness:
            detail = f"  witness {result.witness}"
        elif result.violation:
            detail = f"  violation {result.violation}"
        print(f"{label:24} {result.holds!s}{detail}")


if __name__ == "__main__":
    main()
