# pointltl

Evaluate temporal formulas over selected program points in small Qiskit circuits.
A point marks a boundary after a complete instruction. The evaluator tracks the
quantum state and probability of each classical record, then checks the formula
on the selected interval. Marking a point adds no gates or measurements.

## Installation

Use Python 3.10 or later. From the repository root, run

```sh
python -m pip install .
```

The example and tests were checked with Qiskit 2.4.1 and NumPy 2.2.6.

## A measurement and a correction

The circuit measures a qubit in an equal superposition. A conditional X gate
then returns it to zero. The formula asks whether the probability of zero
reaches one between the measurement and the end of the correction.

```python
from qiskit import QuantumCircuit
import pointltl as tl

qc = QuantumCircuit(1, 1)
qc.h(0)
qc.measure(0, 0)
tl.point(qc, "measured")
with qc.if_test((qc.clbits[0], 1)):
    qc.x(0)
tl.point(qc, "corrected")

zero = tl.Atom("zero", "=", 1, qubits=(0,), effect=[[1, 0], [0, 0]])
spec = tl.Specification(("measured", "corrected"), tl.Eventually(zero))
result = tl.evaluate(qc, spec)
assert result.holds and result.witness == "corrected"
```

Use `tl.assert_at(qc, name, assertion)` to attach a state assertion at one
point or `tl.inject(qc, spec)` to attach a scoped formula. Read them with
`tl.extract(qc)` and check them together with `tl.evaluate_all(qc)`.
The temporal operators are `Next`, `Until`, `Eventually` and `Always`.
Both endpoints are included. `Next` is false at the last selected point.

## Five-qubit example

Run these commands from the repository root.

```sh
python ghz_example.py
python -m unittest discover -s tests
```

The example compares success reports during repeated preparation attempts
and three gate schedules before an ancilla reset. With a fault in round
four, raising the reporting threshold from 7/8 to 15/16 changes the verdict.

```python
from ghz_example import circuit, preparation
from pointltl import evaluate

qc = circuit(rounds=4, fault_round=4)
early = evaluate(qc, preparation(4, threshold=7/8)["prep"])
late = evaluate(qc, preparation(4, threshold=15/16)["prep"])
assert early.holds and early.witness == "l3"
assert not late.holds and late.violation == "l4"
```

## Scope of the simulator

The simulator supports unitary gates, computational-basis measurements,
resets, barriers, bit or register equality tests and finite `for_loop` blocks.
Place annotations at top-level boundaries before transpilation. To mark
individual rounds, construct the rounds with a Python loop. Annotations
are stored in memory in the circuit metadata.

The simulator uses dense density matrices. Probability comparisons use
an absolute tolerance of `1e-12` by default. Pass `atol` to change it.
