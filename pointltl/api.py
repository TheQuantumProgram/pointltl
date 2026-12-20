"""In-memory program points, specification annotations and formula evaluation."""

from copy import deepcopy
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from qiskit.circuit import ControlFlowOp
from qiskit.quantum_info import DensityMatrix, Operator

from .logic import At, Specification, _index, _name, verdict
from .sim import simulate

_KEY = "pointltl"


@dataclass(frozen=True)
class _Annotations:
    points: tuple = ()
    specs: tuple = ()
    prefix: tuple = ()


def _prefix(qc, count):
    # An outer Qiskit instruction can compare equal after its body was edited.
    def snapshot(item):
        op = item.operation
        if isinstance(op, ControlFlowOp):
            bodies = tuple(tuple(map(snapshot, body.data)) for body in op.blocks)
            return item, bodies
        return item

    return tuple(map(snapshot, qc.data[:count]))


def _annotations(qc):
    # Qiskit queues the instructions of an open builder outside qc.data.
    if getattr(qc, "_control_flow_scopes", ()):
        raise ValueError("Mark a shared boundary after the control-flow block closes")
    data = qc.metadata.get(_KEY, _Annotations())
    if not isinstance(data, _Annotations):
        raise ValueError("Unexpected circuit metadata under 'pointltl'")
    if data.prefix != _prefix(qc, len(data.prefix)):
        raise ValueError("The marked circuit prefix changed. Mark the new circuit again.")
    return data


def point(qc, name, *, index=None):
    """Name a top-level boundary, by default after the current last instruction."""
    data = _annotations(qc)
    name = _name(name)
    if name in dict(data.points):
        raise ValueError(f"Duplicate point {name!r}")
    count = len(qc.data) if index is None else _index(index)
    if count > len(qc.data):
        raise ValueError("Point lies beyond the end of the circuit")
    # Stable order allows distinct positions for consecutive idle layers.
    marks = sorted((*data.points, (name, count)), key=lambda pair: pair[1])
    prefix = deepcopy(_prefix(qc, marks[-1][1]))
    qc.metadata[_KEY] = replace(data, points=tuple(marks), prefix=prefix)


def program_points(qc):
    """Return a copy of the ordered mapping from names to instruction counts."""
    return dict(_annotations(qc).points)


def _select(marks, points):
    if points is None:
        return tuple(marks)
    if isinstance(points, str):
        raise ValueError("Pass a sequence of point names")
    chosen = tuple(points)
    keep = set(chosen)
    if not chosen or tuple(p for p in marks if p in keep) != chosen:
        raise ValueError("Selected points must be distinct and in program order")
    return chosen


def _scope(qc, spec, chosen):
    if not isinstance(spec, Specification):
        raise TypeError("Expected a Specification or At(...)")
    start, end = spec.scope
    if start not in chosen or end not in chosen:
        raise ValueError(f"Both endpoints {spec.scope!r} must be selected")
    a, b = chosen.index(start), chosen.index(end)
    if a > b:
        raise ValueError("Scope endpoints are reversed")
    for atom in spec.atoms():
        if any(i >= qc.num_clbits for pattern in atom.when_any for i, _ in pattern):
            raise ValueError(f"Unknown classical bit in {atom.name!r}")
        if any(i >= qc.num_qubits for i in atom.qubits):
            raise ValueError(f"Unknown qubit in {atom.name!r}")
    return chosen[a:b + 1]


def observations(qc, spec, *, points=None):
    """Return the atoms to evaluate at each selected point, retaining the scope."""
    names = _scope(qc, spec, _select(program_points(qc), points))
    return dict.fromkeys(names, spec.atoms())


def inject(qc, spec):
    """Attach a specification without appending any gates or measurements."""
    data = _annotations(qc)
    _scope(qc, spec, tuple(dict(data.points)))
    qc.metadata[_KEY] = replace(data, specs=(*data.specs, spec))


def assert_at(qc, name, assertion):
    """Attach a state assertion as the single-point specification @name:assertion."""
    inject(qc, At(name, assertion))


def extract(qc):
    """Read the attached specifications in insertion order."""
    return _annotations(qc).specs


@dataclass(frozen=True)
class Result:
    holds: bool
    witness: str | None
    violation: str | None
    points: tuple[str, ...]
    probabilities: dict[str, dict[str, float]]
    labels: dict[str, frozenset[str]]


def _probability(atom, blocks):
    """Sum Tr(E Omega(c)) over matching records. Each block includes its weight."""
    effect = None if atom.effect is None else Operator(np.asarray(atom.effect))
    total = 0.0
    for bits, rho in blocks.items():
        if any(all((bits >> i) & 1 == value for i, value in pattern)
               for pattern in atom.when_any):
            if effect is None:
                total += rho.trace().real
            else:
                total += DensityMatrix(rho).expectation_value(effect, list(atom.qubits)).real
    return float(total)


def _evaluate(qc, specs, points, initial_state, initial_bits, atol):
    if not isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    marks = program_points(qc)
    chosen = _select(marks, points)
    scopes = [_scope(qc, spec, chosen) for spec in specs]
    stops = {marks[name] for scope in scopes for name in scope}
    snapshots = simulate(qc, stops, initial_state=initial_state, initial_bits=initial_bits)
    results = []
    for spec, names in zip(specs, scopes):
        atoms = spec.atoms()
        probabilities, labels = {}, {}
        for name in names:
            blocks = snapshots[marks[name]]
            values = {p.name: _probability(p, blocks) for p in atoms}
            probabilities[name] = values
            labels[name] = frozenset(p.name for p in atoms if p.holds(values[p.name], atol))
        answer = verdict(spec.formula, list(labels.values()), names)
        results.append(Result(*answer, names, probabilities, labels))
    return tuple(results)


def evaluate(qc, spec, *, points=None, initial_state=None, initial_bits=0, atol=1e-12):
    """Check a specification from its left endpoint to its inclusive right endpoint."""
    return _evaluate(qc, (spec,), points, initial_state, initial_bits, atol)[0]


def evaluate_all(qc, *, points=None, initial_state=None, initial_bits=0, atol=1e-12):
    """Check all injected specifications in order using one simulation."""
    specs = extract(qc)
    if not specs:
        return ()
    return _evaluate(qc, specs, points, initial_state, initial_bits, atol)
