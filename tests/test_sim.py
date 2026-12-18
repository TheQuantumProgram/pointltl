"""Analytic checks for the pointltl circuit simulator."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import DensityMatrix, Statevector

from pointltl.sim import simulate


class TestSimulation(unittest.TestCase):
    def test_bell_measurement_preserves_both_outcomes(self):
        circuit = QuantumCircuit(2, 2)
        circuit.h(1)
        circuit.s(1)
        circuit.cx(1, 0)
        circuit.measure(1, 1)
        states = simulate(circuit, [0, 3, 4], initial_bits=1)
        psi = np.array([1, 0, 0, 1j]) / np.sqrt(2)
        assert_allclose(states[0][1], np.diag([1, 0, 0, 0]))
        assert_allclose(states[3][1], np.outer(psi, psi.conj()), atol=1e-14)
        self.assertEqual(set(states[4]), {1, 3})
        assert_allclose(states[4][1], np.diag([0.5, 0, 0, 0]))
        assert_allclose(states[4][3], np.diag([0, 0, 0, 0.5]))

    def test_overwriting_merges_histories_at_conditional_exit(self):
        circuit = QuantumCircuit(2, 1)
        circuit.h(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], 1)) as otherwise:
            circuit.measure(1, 0)  # Both paths now have record 0.
        with otherwise:
            circuit.x(1)
        state = simulate(circuit, [3])[3]
        self.assertEqual(set(state), {0})
        assert_allclose(state[0], np.diag([0, 0.5, 0.5, 0]))

    def test_nested_register_condition_and_wire_permutation(self):
        block = QuantumCircuit(2, 2)
        with block.if_test((block.cregs[0], 2)):
            block.x(0)
            block.measure(0, 0)
        circuit = QuantumCircuit(3, 2)
        # Local bit 1 is global bit 0. Local qubit 0 is global qubit 2.
        circuit.if_else((circuit.clbits[0], 1), block, None, [2, 0], [1, 0])
        state = simulate(circuit, [1], initial_bits=1)[1]
        self.assertEqual(set(state), {3})
        assert_allclose(state[3], np.diag([0, 0, 0, 0, 1, 0, 0, 0]))

    def test_for_loop_binding_and_control_flow(self):
        circuit = QuantumCircuit(2, 1)
        with circuit.for_loop(range(2)) as i:
            circuit.rx(i * np.pi, 1)
            circuit.measure(1, 0)
        with circuit.for_loop(range(3)):
            with circuit.if_test((circuit.clbits[0], 1)):
                circuit.x(0)
        states = simulate(circuit, [1, 2])
        assert_allclose(states[1][1], np.diag([0, 0, 1, 0]), atol=1e-14)
        assert_allclose(states[2][1], np.diag([0, 0, 0, 1]), atol=1e-14)

    def test_reset_and_initial_density(self):
        circuit = QuantumCircuit(2, 1)
        circuit.measure(0, 0)
        circuit.reset(1)
        rho = DensityMatrix(np.diag([0.1, 0.2, 0.3, 0.4]))
        state = simulate(circuit, [2], initial_state=rho)[2]
        assert_allclose(state[0], np.diag([0.4, 0, 0, 0]))
        assert_allclose(state[1], np.diag([0, 0.6, 0, 0]))

    def test_barrier_preserves_state_and_snapshots_are_independent(self):
        circuit = QuantumCircuit(1)
        circuit.barrier()
        states = simulate(circuit, [0, 1], initial_state=Statevector.from_label("+"))
        states[0][0][0, 0] = 0
        assert_allclose(states[1][0], np.full((2, 2), 0.5))

    def test_keep_small_nonzero_probabilities(self):
        circuit = QuantumCircuit(1, 1)
        circuit.ry(1e-8, 0)
        circuit.measure(0, 0)
        rho = simulate(circuit, [2])[2][1]
        assert_allclose(np.trace(rho), np.sin(5e-9) ** 2, atol=0)

    def test_invalid_initial_state_and_boundaries(self):
        circuit = QuantumCircuit(1, 1)
        for state in ([1, 1], [1, 0, 0], [np.nan, 0], np.eye(2),
                      [[0.5, 1], [0, 0.5]], np.diag([1.1, -0.1])):
            with self.subTest(state=state), self.assertRaises(ValueError):
                simulate(circuit, [0], initial_state=state)
        for stop in (-1, 0.5, 1):
            with self.subTest(stop=stop), self.assertRaises(ValueError):
                simulate(circuit, [stop])
        with self.assertRaises(ValueError):
            simulate(circuit, [0], initial_bits=2)

    def test_unsupported_instructions(self):
        circuit = QuantumCircuit(1, 1)
        with circuit.if_test((circuit.clbits[0], 1)):
            with circuit.while_loop((circuit.clbits[0], 1)):
                circuit.h(0)
        with self.assertRaisesRegex(ValueError, "while_loop"):
            simulate(circuit, [1])
        circuit = QuantumCircuit(1)
        circuit.rx(Parameter("theta"), 0)
        with self.assertRaisesRegex(ValueError, "bind"):
            simulate(circuit, [1])


if __name__ == "__main__":
    unittest.main()
