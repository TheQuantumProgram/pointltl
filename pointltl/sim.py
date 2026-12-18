"""Density-matrix simulation of a finite Qiskit circuit at program points."""

from collections.abc import Iterable
from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import (
    Barrier, ClassicalRegister, Clbit, ForLoopOp, Gate, IfElseOp, Measure, Reset,
)
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator


Blocks = dict[int, np.ndarray]
_ATOL = 1e-12
_PROJECTORS = (Operator.from_label("0"), Operator.from_label("1"))


def _initial_density(n, state):
    size = 1 << n
    if state is None:
        rho = np.zeros((size, size), complex)
        rho[0, 0] = 1
        return rho
    rho = np.asarray(state, dtype=complex)
    if not np.isfinite(rho).all():
        raise ValueError("initial_state contains nonfinite entries")
    if rho.shape == (size,):
        if abs(np.vdot(rho, rho) - 1) > _ATOL:
            raise ValueError("initial_state vector must have unit norm")
        return np.outer(rho, rho.conj())
    if rho.shape != (size, size):
        raise ValueError(f"initial_state must be a vector or density matrix for {n} qubits")
    if (not np.allclose(rho, rho.conj().T, atol=_ATOL, rtol=0)
            or abs(np.trace(rho) - 1) > _ATOL
            or np.linalg.eigvalsh(rho).min() < -_ATOL):
        raise ValueError("initial_state must be positive semidefinite with unit trace")
    return rho


def _add(blocks, bits, rho):
    # Overwriting classical bits can give distinct histories the same valuation.
    if bits in blocks:
        blocks[bits] = blocks[bits] + rho
    elif np.any(rho):
        blocks[bits] = rho


def _partition(blocks, condition, cmap):
    if not isinstance(condition, tuple):
        raise ValueError("if_else requires a (Clbit or ClassicalRegister, value) condition")
    operand, expected = condition
    if isinstance(operand, Clbit):
        operand = [operand]
    elif not isinstance(operand, ClassicalRegister):
        raise ValueError("unsupported classical condition")
    indices = [cmap[bit] for bit in operand]
    yes, no = {}, {}
    for bits, rho in blocks.items():
        value = sum(((bits >> index) & 1) << i for i, index in enumerate(indices))
        group = yes if value == expected else no
        group[bits] = rho
    return yes, no


def _body(circuit, qargs, cargs, blocks):
    # Control-flow blocks have their own local wire order.
    qmap = dict(zip(circuit.qubits, qargs, strict=True))
    cmap = dict(zip(circuit.clbits, cargs, strict=True))
    for item in circuit.data:
        blocks = _step(item, qmap, cmap, blocks)
    return blocks


def _step(item, qmap, cmap, blocks):
    op = item.operation
    qargs = [qmap[q] for q in item.qubits]
    cargs = [cmap[c] for c in item.clbits]
    if isinstance(op, Barrier):
        return blocks
    if isinstance(op, Gate):
        try:
            gate = Operator(op)
        except (QiskitError, TypeError) as exc:
            raise ValueError(f"cannot construct a matrix for {op.name}") from exc
        if not gate.is_unitary(atol=_ATOL, rtol=0):
            raise ValueError(f"gate {op.name} is not unitary")
        return {bits: DensityMatrix(rho).evolve(gate, qargs).data
                for bits, rho in blocks.items()}
    if isinstance(op, Measure):
        output = {}
        mask = 1 << cargs[0]
        for bits, rho in blocks.items():
            for outcome, projector in enumerate(_PROJECTORS):
                # The trace of this block already includes the outcome probability.
                part = DensityMatrix(rho).evolve(projector, qargs).data
                _add(output, (bits & ~mask) | (outcome << cargs[0]), part)
        return output
    if isinstance(op, Reset):
        return {bits: DensityMatrix(rho).reset(qargs).data for bits, rho in blocks.items()}
    if isinstance(op, IfElseOp):
        yes, no = _partition(blocks, op.condition, cmap)
        yes = _body(op.blocks[0], qargs, cargs, yes)
        if len(op.blocks) == 2:
            no = _body(op.blocks[1], qargs, cargs, no)
        for bits, rho in no.items():
            _add(yes, bits, rho)
        return yes
    if isinstance(op, ForLoopOp):
        indices, parameter, body = op.params
        for index in indices:
            iteration = body
            if parameter is not None:
                iteration = body.assign_parameters({parameter: index}, strict=False)
            blocks = _body(iteration, qargs, cargs, blocks)
        return blocks
    raise ValueError(f"unsupported circuit operation: {op.name}")


def simulate(circuit: QuantumCircuit, stops: Iterable[int], *, initial_state=None,
             initial_bits: int = 0) -> dict[int, Blocks]:
    """Return classical--quantum blocks after each requested instruction count.

    The initial quantum state is a state vector or density matrix, defaulting
    to all zero qubits. Bit i has weight 2**i in either register. Each output
    block is unnormalized, with trace equal to its classical probability.
    Missing classical values have zero probability. Boundary 0 is entry.
    A complete conditional or for loop counts as one top-level instruction.
    """
    if circuit.parameters:
        raise ValueError("bind all free circuit parameters before simulation")
    if not isinstance(initial_bits, Integral) or not 0 <= initial_bits < 1 << circuit.num_clbits:
        raise ValueError("initial_bits must fit the circuit's classical register")
    wanted = set(stops)
    if any(not isinstance(i, Integral) or not 0 <= i <= len(circuit.data) for i in wanted):
        raise ValueError("stops must be integer boundaries in the circuit")
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    cmap = {c: i for i, c in enumerate(circuit.clbits)}
    blocks = {int(initial_bits): _initial_density(circuit.num_qubits, initial_state)}
    snapshots = {}
    for index in range(len(circuit.data) + 1):
        if index in wanted:
            snapshots[index] = {bits: rho.copy() for bits, rho in blocks.items()}
        if index < len(circuit.data):
            blocks = _step(circuit.data[index], qmap, cmap, blocks)
    return snapshots
