# pointltl

Verify temporal properties of a Qiskit circuit on a given input by simulation.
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

## Four-qubit example

Run these commands from the repository root.

```sh
python ghz_example.py
python -m unittest discover -s tests
```

The program prepares a GHZ state at `l1`, measures the first qubit at `l2`
and uses the outcome to reset the second qubit at `l3`. The assertion `A`
checks whether a computational-basis measurement would give four identical
bits with certainty. This condition also holds for a mixture of 0000 and
1111, so it cannot certify GHZ coherence.

The first measurement is stored in classical bit `m`. A separate bit
`b` starts at zero and controls the loop. Each round applies a Hadamard
gate to qubit 4, uses it as the control for two CNOT gates on qubits 2
and 3, then measures qubit 4 into `b`. The loop reads the updated bit
before the next round. Outcome 1 ends the loop. Outcome 0 leaves qubit 4
in |0⟩, ready for the next Hadamard gate on that same qubit.

The assertion `R` requires qubit 2 to be zero with certainty. It holds
after the correction at `l3` and fails after the first round at `l4`.
The assertion `C` requires a measurement of qubit 2 to agree with `b`
with certainty. This holds at `l3` and every subsequent round boundary.

The assertion `S` requires the probability of `b=1` to reach at least 3/4.
The example checks nine properties. The code below checks the reset at
`l3` and compares `Eventually(S)` with `Until(R, S)` over the first two rounds.

```python
from ghz_example import circuit, R, S
import pointltl as tl

qc = circuit(rounds=2)
scope = ("l3", "l5")
tl.assert_at(qc, "l3", R)
tl.inject(qc, tl.Specification(scope, tl.Eventually(S)))
tl.inject(qc, tl.Specification(scope, tl.Until(R, S)))
reset, deadline, waiting = tl.evaluate_all(qc)
print(reset.holds, deadline.holds, waiting.holds, waiting.violation)
```

The output is `True True False l4`. The reset succeeds at `l3`. The exit
probability rises from 1/2 at `l4` to 3/4 at `l5`, so `Eventually(S)` holds.
The formula `Until(R, S)` also requires qubit 2 to stay at zero until the
threshold is reached. That requirement already fails at `l4`.

The function `ghz_example.unbounded_circuit()` builds the Qiskit program
with a native `while_loop`. For evaluation, `circuit(rounds=2)` unfolds
two guarded rounds. Branches with `b=1` skip later rounds and
retain their probability. For longer prefixes, round j ends at point
`l{3+j}`. The paper's trace selects two rounds and uses `l6` for the
analytically derived exit. The simulated two-round prefix ends at `l5`.

## Scope of the simulator

The simulator supports unitary gates, computational-basis measurements,
resets, barriers, bit or register equality tests and finite `for_loop` blocks.
Place annotations at top-level boundaries before transpilation. To mark
individual rounds, construct the rounds with a Python loop. Annotations
are stored in memory in the circuit metadata.

The simulator uses dense density matrices. Probability comparisons use
an absolute tolerance of `1e-12` by default. Pass `atol` to change it.
