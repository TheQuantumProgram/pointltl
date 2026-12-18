"""Algorithm 1, Table 1 and Figure 3 using annotated Qiskit circuits.

Run with `python ghz_example.py`. In Python, try changing the threshold in
`preparation(4, threshold=15/16)` or the points supplied to `evaluate_all`.
"""

import numpy as np
from qiskit import QuantumCircuit

from pointltl import (
    Always, And, At, Atom, Eventually, Next, Not, Specification, Until,
    evaluate_all, inject, point,
)

# Qiskit's least significant qubit is the rightmost factor in |q1 q2 q3 q4 a>.
q1, q2, q3, q4, a = 4, 3, 2, 1, 0
SCHEDULES = {
    "reference": ((q1, q2), (), (q3, q4), ()),
    "version_1": ((q1,), (), (q2,), (q3, q4)),
    "version_2": ((q1, q2), (q3,), (), (q4,)),
}


def circuit(rounds=3, fault_round=None, schedule="reference"):
    """Unroll the bounded loop so each round has its own program point."""
    if rounds < 1 or (fault_round is not None and not 1 <= fault_round <= rounds):
        raise ValueError("Use at least one round and place any fault within the loop")
    qc = QuantumCircuit(5, 1)
    m = qc.clbits[0]
    point(qc, "l0")
    for j in range(1, rounds + 1):
        with qc.if_test((m, 0)):
            qc.h(a)
            for q in (q1, q2, q3, q4):
                qc.cx(a, q)
            qc.h(a)
            qc.measure(a, m)
            with qc.if_test((m, 0)):
                for q in (q2, q3, q4):
                    qc.cx(q1, q)
                qc.h(q1)
            if j == fault_round:
                # The outer guard excludes branches that succeeded earlier.
                with qc.if_test((m, 1)):
                    qc.z(q1)
        point(qc, f"l{j}")

    # lB also serves as r0. An idle layer still has its own program point.
    for i, layer in enumerate(SCHEDULES[schedule], start=1):
        for q in layer:
            qc.z(q)
        point(qc, f"r{i}")
    with qc.if_test((m, 1)):
        qc.x(a)
    point(qc, "r5")
    return qc


# The probabilities in M and C measure errors. Each must be zero.
E0, E1 = np.diag([1, 0]), np.diag([0, 1])
g_minus = (np.eye(16)[0] - np.eye(16)[-1]) / np.sqrt(2)
P_minus = np.outer(g_minus, g_minus)
M = And(
    Atom("m0a1", "=", 0, when={0: 0}, qubits=(a,), effect=E1),
    Atom("m1a0", "=", 0, when={0: 1}, qubits=(a,), effect=E0),
)
C = Atom("C", "=", 0, when={0: 1}, qubits=(q4, q3, q2, q1), effect=np.eye(16) - P_minus)
D = And(M, C)
Zero = Atom("Zero", "=", 1, qubits=(a,), effect=E0)


def preparation(rounds=3, threshold=7 / 8):
    """Require reliable reports through the first round that meets S."""
    S = Atom("S", ">=", threshold, when={0: 1})
    end = f"l{rounds}"
    scope = ("l0", end)
    return {
        "rate": Specification(scope, Eventually(S)),
        "anc": Specification(scope, Until(M, And(S, M))),
        "prep": Specification(scope, Until(D, And(S, D))),
        "endpoint": At(end, And(S, D)),
        "throughout": Specification(scope, And(Eventually(S), Always(D))),
    }


def reset(rounds=3):
    """Compare reliability, immediate reset and recovery before reset."""
    scope = (f"l{rounds}", "r5")
    recovery = Eventually(And(Not(D), Eventually(And(D, Eventually(Zero)))))
    return {
        "reset": Specification(scope, Until(D, Zero)),
        "next": Specification(scope, And(D, Next(Zero))),
        "recover": Specification(scope, recovery),
    }


def main():
    print("Table 1    Preparation with a reporting threshold of 7/8")
    print("B  Extra Z in round  Reported   Joint   Rate   Prep   Endpoint   Prep witness")
    for rounds, fault in [(2, None), (3, None), (3, 2), (4, None), (4, 4)]:
        qc = circuit(rounds, fault)
        for spec in preparation(rounds).values():
            inject(qc, spec)
        rate, _, prep, endpoint, _ = evaluate_all(qc)
        p = prep.probabilities[f"l{rounds}"]
        joint = p["S"] - p["C"]  # Reported probability minus incorrect reports.
        print(f"{rounds}  {fault or '-'!s:16}  {p['S']:8.4f}  {joint:6.4f}   "
              f"{rate.holds!s:6} {prep.holds!s:6} {endpoint.holds!s:10} {prep.witness or '-'}")

    print("\nFigure 3    Reliability until reset with l3 serving as r0")
    print("Schedule     Points       Reset   Next    Recover   Reset violation")
    for schedule in SCHEDULES:
        qc = circuit(schedule=schedule)
        for spec in reset().values():
            inject(qc, spec)
        for name, points in [
            ("all", None),
            ("endpoints", ("l3", "r5")),
            ("with r2", ("l3", "r2", "r5")),
            ("common", ("l3", "r2", "r4", "r5")),
        ]:
            reliable, immediate, recovery = evaluate_all(qc, points=points)
            print(f"{schedule:12} {name:12} {reliable.holds!s:7} {immediate.holds!s:7} "
                  f"{recovery.holds!s:9} {reliable.violation or '-'}")


if __name__ == "__main__":
    main()
