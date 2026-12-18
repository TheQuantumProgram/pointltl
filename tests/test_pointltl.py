"""Public API, finite scopes and the five-qubit example."""

from fractions import Fraction
import unittest

import numpy as np
from qiskit import QuantumCircuit

from ghz_example import circuit, preparation, reset
from pointltl import (
    TRUE, Always, And, At, Atom, Eventually, Next, Not, Or, Specification, Until,
    assert_at, evaluate, evaluate_all, extract, inject, observations, point, program_points,
)


ZERO = Atom("Zero", "=", 1, qubits=(0,), effect=np.diag([1, 0]))
BIT = Atom("Set", ">=", Fraction(1, 2), when={0: 1})


class ProgramPointTests(unittest.TestCase):
    def test_injection_extraction_and_copy(self):
        qc = QuantumCircuit(1, 1)
        qc.metadata["task"] = "reset"
        qc.h(0)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(0)
        original = tuple(qc.data)
        point(qc, "end")
        point(qc, "measured", index=2)
        assert_at(qc, "end", ZERO)
        temporal = Specification(("measured", "end"), Until(BIT, ZERO))
        inject(qc, temporal)
        self.assertEqual(program_points(qc), {"measured": 2, "end": 3})
        self.assertEqual(extract(qc), (At("end", ZERO), temporal))
        self.assertEqual(observations(qc, temporal), dict.fromkeys(temporal.scope, (BIT, ZERO)))
        local, result = evaluate_all(qc)
        self.assertTrue(local.holds and result.holds)
        self.assertEqual(result.witness, "end")
        self.assertAlmostEqual(result.probabilities["measured"]["Zero"], .5)
        self.assertEqual(result.labels["measured"], {"Set"})
        self.assertEqual(tuple(qc.data), original)
        self.assertEqual(qc.metadata["task"], "reset")
        copied = qc.copy()
        assert_at(copied, "measured", BIT)
        self.assertEqual(len(extract(qc)), 2)
        self.assertTrue(evaluate_all(copied)[2].holds)

    def test_joint_events_are_weighted_and_keep_phase(self):
        qc = QuantumCircuit(2, 1)
        qc.h(1)
        qc.s(1)
        qc.h(0)
        qc.measure(0, 0)
        point(qc, "read")
        y_plus = np.array([[1, -1j], [1j, 1]]) / 2
        joint = Atom("Y+", "=", .5, when={0: 1}, qubits=(1,), effect=y_plus)
        y_plus[:] = 0  # Atom owns an immutable copy.
        self.assertTrue(evaluate(qc, At("read", joint)).holds)

    def test_local_qubit_order_and_initial_input(self):
        qc = QuantumCircuit(3, 2)
        point(qc, "entry")
        obs = Atom("match", "=", 1, when={0: 0, 1: 1}, qubits=(2, 0),
                   effect=np.diag([0, 1, 0, 0]))
        options = dict(initial_state=np.eye(8)[4], initial_bits=2)
        self.assertTrue(evaluate(qc, At("entry", obs), **options).holds)
        self.assertFalse(evaluate(qc, At("entry", obs)).holds)

    def test_same_boundary_multiple_labels_and_strong_next(self):
        qc = QuantumCircuit(1)
        point(qc, "a")
        point(qc, "b")
        qc.x(0)
        point(qc, "c")
        spec = Specification(("a", "c"), Next(ZERO))
        self.assertTrue(evaluate(qc, spec).holds)
        short = evaluate(qc, spec, points=["a", "c"])
        self.assertFalse(short.holds)
        self.assertEqual(short.violation, "c")
        self.assertFalse(evaluate(qc, Specification(("b", "b"), Next(TRUE))).holds)
        self.assertTrue(evaluate(qc, Specification(("b", "b"), Until(Not(TRUE), ZERO))).holds)

    def test_witness_violation_and_deadline(self):
        qc = QuantumCircuit(1)
        point(qc, "a")
        qc.x(0)
        point(qc, "b")
        qc.x(0)
        point(qc, "c")

        def run(phi, end="c"):
            return evaluate(qc, Specification(("a", end), phi))

        self.assertEqual(run(Always(ZERO)).violation, "b")
        self.assertEqual(run(And(Eventually(ZERO), Always(ZERO))).violation, "b")
        self.assertEqual(run(Until(ZERO, Not(TRUE))).violation, "b")
        self.assertEqual(run(Until(ZERO, Not(ZERO))).witness, "b")
        self.assertEqual(run(Eventually(Not(TRUE)), "b").violation, "b")
        self.assertEqual(run(Until(Not(TRUE), TRUE)).witness, "a")
        self.assertTrue(run(Or(ZERO, Not(ZERO))).holds)

    def test_tolerance_at_the_threshold(self):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.measure(0, 0)
        point(qc, "p")
        for sign in ("<", "<=", "=", ">=", ">"):
            test = Atom("p", sign, .5, when={0: 1})
            self.assertEqual(evaluate(qc, At("p", test)).holds, "=" in sign)
        with self.assertRaises(ValueError):
            evaluate(qc, At("p", BIT), atol=np.nan)

    def test_malformed_annotations(self):
        qc = QuantumCircuit(1, 1)
        point(qc, "a")
        with qc.if_test((qc.clbits[0], 0)):
            qc.h(0)
            with self.assertRaises(ValueError):
                point(qc, "branch")
        point(qc, "b")
        with self.assertRaises(ValueError):
            point(qc, "a")
        with self.assertRaises(ValueError):
            assert_at(qc, "a", Next(ZERO))
        for bad in [("a", "z"), ("b", "a")]:
            with self.assertRaises(ValueError):
                inject(qc, Specification(bad, TRUE))
        self.assertEqual(extract(qc), ())
        for chosen in [("b",), ("b", "a"), ("a", "a", "b"), ("a", "x", "b")]:
            with self.assertRaises(ValueError):
                evaluate(qc, Specification(("a", "b"), TRUE), points=chosen)
        qc.data.clear()
        with self.assertRaises(ValueError):
            program_points(qc)

    def test_edit_inside_marked_conditional(self):
        qc = QuantumCircuit(1, 1)
        with qc.if_test((qc.clbits[0], 0)):
            qc.x(0)
        point(qc, "end")
        qc.data[0].operation.blocks[0].x(0)
        with self.assertRaisesRegex(ValueError, "prefix changed"):
            evaluate(qc, At("end", ZERO))

    def test_bad_atoms(self):
        for params in [dict(threshold=2), dict(threshold=float("nan")), dict(when={0: 2}),
                       dict(qubits=(0,), effect=np.eye(2) * 2), dict(qubits=(0, 0), effect=np.eye(4)),
                       dict(qubits=(1,), effect=[[0, 1], [0, 0]]), dict(effect=np.eye(2))]:
            with self.assertRaises(ValueError):
                Atom("a", "=", **{"threshold": 1, **params})
        with self.assertRaises(ValueError):
            At("p", And(ZERO, Atom("Zero", "=", .25)))
        qc = QuantumCircuit(1)
        point(qc, "p")
        with self.assertRaises(ValueError):
            evaluate(qc, At("p", BIT))


class PreparationTests(unittest.TestCase):
    def test_threshold_changes_the_obligation(self):
        qc = circuit(rounds=4, fault_round=4)
        early = evaluate(qc, preparation(4, threshold=7 / 8)["prep"])
        late = evaluate(qc, preparation(4, threshold=15 / 16)["prep"])
        self.assertTrue(early.holds)
        self.assertEqual(early.witness, "l3")
        self.assertFalse(late.holds)
        self.assertEqual(late.violation, "l4")

    def test_reset_interval(self):
        qc = circuit(schedule="version_1")
        spec = reset()["reset"]
        self.assertEqual(evaluate(qc, spec).violation, "r1")
        self.assertTrue(evaluate(qc, spec, points=("l3", "r5")).holds)
        selected = evaluate(qc, spec, points=("l3", "r2", "r4", "r5"))
        self.assertEqual(selected.violation, "r2")


if __name__ == "__main__":
    unittest.main()
