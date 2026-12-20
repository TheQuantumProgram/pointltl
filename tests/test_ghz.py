"""Check the three stages and the scopes of the four-qubit example."""

import unittest

import numpy as np
from qiskit import QuantumCircuit

from ghz_example import (
    A, B00, B10, B11, C, R, S, b, circuit, m, properties, q2, q3, q4, unbounded_circuit,
)
from pointltl import (
    At, Atom, Eventually, Specification, Until, assert_at, evaluate, evaluate_all,
    extract, inject, point, program_points,
)
from pointltl.sim import simulate


class FourQubitTests(unittest.TestCase):
    def test_state_preparation_and_feedback(self):
        qc = circuit()
        self.assertEqual(list(program_points(qc)), ["l1", "l2", "l3", "l4", "l5"])
        # Agreement tests the whole span of 0000 and 1111, including mixtures.
        self.assertTrue(evaluate(qc, At("l1", A)).holds)
        self.assertTrue(evaluate(qc, At("l2", A)).holds)
        for name, expected in (("l2", [.5, .5, 0, .5]), ("l3", [.5, 0, .5, 1])):
            for atom, p in zip((B00, B11, B10, R), expected, strict=True):
                with self.subTest(name=name, atom=atom.name):
                    result = evaluate(qc, At(name, atom))
                    self.assertAlmostEqual(result.probabilities[name][atom.name], p)

    def test_nine_properties(self):
        qc = circuit()
        checks = properties()
        for prop in checks.values():
            inject(qc, prop)
        expected = {
            "@l1: A": (True, "l1", None),
            "[l2,l3]: G B00": (True, None, None),
            "[l2,l3]: B11 AND X B10": (True, None, None),
            "[l1,l3]: A U R": (True, "l3", None),
            "[l3,l5]: G R": (False, None, "l4"),
            "[l3,l5]: G C": (True, None, None),
            "[l3,l4]: F S": (False, None, "l4"),
            "[l3,l5]: F S": (True, "l5", None),
            "[l3,l5]: R U S": (False, None, "l4"),
        }
        self.assertEqual(list(checks), list(expected))
        for label, result in zip(checks, evaluate_all(qc), strict=True):
            with self.subTest(property=label):
                self.assertEqual((result.holds, result.witness, result.violation), expected[label])

    def test_reuse_state_assertions(self):
        qc = circuit(rounds=2)
        qc.metadata["example"] = "four qubits"
        instructions = tuple(qc.data)
        points = program_points(qc)
        scope = ("l3", "l5")
        assert_at(qc, "l3", R)
        inject(qc, Specification(scope, Eventually(S)))
        inject(qc, Specification(scope, Until(R, S)))
        reset, deadline, waiting = evaluate_all(qc)
        self.assertEqual((reset.holds, deadline.holds, waiting.holds, waiting.violation),
                         (True, True, False, "l4"))
        self.assertEqual(extract(qc), (At("l3", R), Specification(scope, Eventually(S)),
                                       Specification(scope, Until(R, S))))
        self.assertEqual(qc.metadata["example"], "four qubits")
        self.assertEqual(program_points(qc), points)
        self.assertEqual(tuple(qc.data), instructions)

    def test_native_while_loop(self):
        native = unbounded_circuit()
        finite = circuit()
        self.assertEqual(list(program_points(native)), ["l1", "l2", "l3"])
        self.assertEqual(native.data[:-1], finite.data[:program_points(finite)["l3"]])
        loop = native.data[-1].operation
        self.assertEqual(loop.name, "while_loop")
        self.assertEqual(loop.condition, (native.clbits[b], 0))
        self.assertEqual(native.num_clbits, 2)
        body = loop.blocks[0]
        self.assertEqual([op.operation.name for op in body.data], ["h", "cx", "cx", "measure"])
        control = native.qubits[q4]
        self.assertEqual([op.qubits for op in body.data], [
            (control,), (control, native.qubits[q2]), (control, native.qubits[q3]), (control,)
        ])
        self.assertEqual(body.data[-1].clbits, (native.clbits[b],))
        for step in finite.data[program_points(finite)["l3"]:]:
            self.assertEqual(step.operation.condition, (finite.clbits[b], 0))
            self.assertEqual(step.operation.blocks[0], body)

    def test_distribution_after_each_round(self):
        qc = circuit(rounds=4)
        marks = program_points(qc)
        states = simulate(qc, marks.values())
        result = evaluate(qc, Specification(("l3", "l7"), Eventually(S)))
        self.assertAlmostEqual(result.probabilities["l3"]["S"], 0)
        for j in range(1, 5):
            name = f"l{3+j}"
            remaining = 2.0**(-j)
            self.assertAlmostEqual(result.probabilities[name]["S"], 1 - remaining)
            self.assertAlmostEqual(evaluate(qc, At(name, R)).probabilities[name]["R"], remaining)
            self.assertTrue(evaluate(qc, At(name, C)).holds)
            blocks = states[marks[name]]
            self.assertEqual(set(blocks), set(range(4)))
            for record, block in blocks.items():
                a, flag = ((record >> bit) & 1 for bit in (m, b))
                mass = (1 - remaining if flag else remaining) / 2
                expected = np.zeros((16, 16))
                # The first qubit retains m. The X gates flip q2 and q3
                # together only on the round that records b=1.
                ket = 8*a + 4*flag + 2*(a ^ flag) + flag
                expected[ket, ket] = mass
                np.testing.assert_allclose(block, expected, rtol=0, atol=1e-12)

    def test_set_exit_bit_skips_the_entire_round(self):
        qc = circuit(rounds=4)
        marks = program_points(qc)
        # Set b=1 at entry. Both values of m must skip all rounds.
        states = simulate(qc, marks.values(), initial_bits=1 << b)
        before = states[marks["l3"]]
        self.assertEqual(set(before), {2, 3})
        for j in range(1, 5):
            after = states[marks[f"l{3+j}"]]
            self.assertEqual(set(after), set(before))
            for key in before:
                np.testing.assert_array_equal(after[key], before[key])

    def test_invalid_rounds(self):
        for count in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                circuit(rounds=count)


class ClassicalUnionTests(unittest.TestCase):
    def test_overlap_is_counted_once(self):
        qc = QuantumCircuit(2, 2)
        qc.h([0, 1])
        qc.measure([0, 1], [0, 1])
        point(qc, "read")
        patterns = [{0: 1}, {1: 1}]
        any_one = Atom("any", "=", .75, when_any=patterns)
        joint = Atom("joint", "=", .5, when_any=patterns, qubits=(0,), effect=np.diag([0, 1]))
        patterns[0][0] = 0  # Atoms retain an immutable copy.
        self.assertTrue(evaluate(qc, At("read", any_one)).holds)
        self.assertTrue(evaluate(qc, At("read", joint)).holds)
        self.assertEqual(Atom("a", "=", .5, when_any=[{0: 1}]), Atom("a", "=", .5, when={0: 1}))

    def test_invalid_patterns(self):
        for patterns in ([], {}, [None], [{-1: 1}], [{1: 2}]):
            with self.assertRaises(ValueError):
                Atom("a", "=", 1, when_any=patterns)
        with self.assertRaises(ValueError):
            Atom("a", "=", 1, when={0: 1}, when_any=[{1: 0}])
        qc = QuantumCircuit(1, 1)
        point(qc, "p")
        with self.assertRaises(ValueError):
            evaluate(qc, At("p", Atom("a", "=", 1, when_any=[{0: 0}, {1: 1}])))


if __name__ == "__main__":
    unittest.main()
