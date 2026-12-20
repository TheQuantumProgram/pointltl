"""Probability assertions and finite-trace temporal formulas (Section 4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real

import numpy as np


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty name")
    return value


def _index(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected a nonnegative integer index")
    return int(value)


def _pattern(bits):
    if not isinstance(bits, Mapping) or any(v not in (0, 1) for v in bits.values()):
        raise ValueError("A classical pattern must map bit indices to 0 or 1")
    return tuple(sorted((_index(i), int(v)) for i, v in bits.items()))


@dataclass(frozen=True, init=False)
class Atom:
    """Joint probability of a classical condition and a local quantum effect.

    Use when for one bit pattern or when_any for a union of patterns.
    A record matching several patterns contributes its probability once.
    """

    name: str
    comparison: str
    threshold: float
    when_any: tuple[tuple[tuple[int, int], ...], ...]
    qubits: tuple[int, ...]
    effect: tuple | None

    def __init__(self, name, comparison, threshold, *, when=None, when_any=None,
                 qubits=(), effect=None):
        if comparison not in ("<", "<=", "=", ">=", ">"):
            raise ValueError("Use one of <, <=, =, >=, >")
        if not isinstance(threshold, Real) or not 0 <= threshold <= 1:
            raise ValueError("Probability threshold must lie in [0, 1]")
        if when_any is None:
            when_any = ({} if when is None else when,)
        elif when is not None:
            raise ValueError("Supply either when or when_any")
        if not isinstance(when_any, (tuple, list)) or not when_any:
            raise ValueError("when_any requires a nonempty list or tuple of bit patterns")
        patterns = tuple(sorted(set(map(_pattern, when_any))))
        wires = tuple(map(_index, qubits))
        if len(set(wires)) != len(wires) or bool(wires) != (effect is not None):
            raise ValueError("Provide an effect and its distinct qubits together")
        if effect is not None:
            matrix = np.asarray(effect, dtype=complex)
            dim = 2 ** len(wires)
            if (matrix.shape != (dim, dim) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix, matrix.conj().T, rtol=0, atol=1e-12)):
                raise ValueError("Expected a finite Hermitian effect on the given qubits")
            eig = np.linalg.eigvalsh(matrix)
            if eig[0] < -1e-12 or eig[-1] > 1 + 1e-12:
                raise ValueError("An effect must satisfy 0 <= E <= I")
            # Store immutable values so formulas can be shared and used as table keys.
            effect = tuple(tuple(row) for row in matrix.tolist())
        object.__setattr__(self, "name", _name(name))
        object.__setattr__(self, "comparison", comparison)
        object.__setattr__(self, "threshold", float(threshold))
        object.__setattr__(self, "when_any", patterns)
        object.__setattr__(self, "qubits", wires)
        object.__setattr__(self, "effect", effect)

    @property
    def when(self):
        """The single bit pattern, or None for a disjunction."""
        return self.when_any[0] if len(self.when_any) == 1 else None

    def holds(self, probability, atol):
        delta = probability - self.threshold
        return {"=": abs(delta) <= atol, "<": delta < -atol, ">": delta > atol,
                "<=": delta <= atol, ">=": delta >= -atol}[self.comparison]


@dataclass(frozen=True)
class _Compound:
    op: str
    args: tuple[Formula, ...] = ()

    def __post_init__(self):
        if not all(isinstance(arg, (Atom, _Compound)) for arg in self.args):
            raise TypeError("Connectives take formulas as arguments")


Formula = Atom | _Compound
TRUE = _Compound("true")


def Not(p): return _Compound("not", (p,))
def And(p, q): return _Compound("and", (p, q))
def Or(p, q): return _Compound("or", (p, q))
def Next(p): return _Compound("X", (p,))
def Eventually(p): return _Compound("F", (p,))
def Always(p): return _Compound("G", (p,))
def Until(p, q): return _Compound("U", (p, q))


def _walk(phi):
    yield phi
    if isinstance(phi, _Compound):
        for arg in phi.args:
            yield from _walk(arg)


@dataclass(frozen=True)
class Specification:
    """A formula and its inclusive interval of selected points."""

    scope: tuple[str, str]
    formula: Formula

    def __post_init__(self):
        if not isinstance(self.scope, (tuple, list)) or len(self.scope) != 2:
            raise ValueError("Supply two scope endpoints")
        object.__setattr__(self, "scope", tuple(map(_name, self.scope)))
        if not isinstance(self.formula, (Atom, _Compound)):
            raise TypeError("Expected a formula")
        self.atoms()  # Check that a label has a unique meaning within the formula.

    def atoms(self):
        by_name = {}
        for p in _walk(self.formula):
            if isinstance(p, Atom) and by_name.setdefault(p.name, p) != p:
                raise ValueError(f"Conflicting definitions for atom {p.name!r}")
        return tuple(by_name.values())


def _is_local(phi):
    return not any(isinstance(p, _Compound) and p.op in ("X", "F", "G", "U")
                   for p in _walk(phi))


def At(name, assertion):
    """Point shorthand @name:assertion. The assertion must be a state formula."""
    if not _is_local(assertion):
        raise ValueError("At takes a state assertion. Use Specification for a temporal formula.")
    return Specification((name, name), assertion)


def verdict(formula, labels, names):
    """Evaluate from the right endpoint, then explain the outermost obligation."""
    n = len(names)

    @lru_cache(maxsize=None)
    def row(phi):
        if isinstance(phi, Atom):
            return [phi.name in label for label in labels]
        op = phi.op
        if op == "true":
            return [True] * n
        a = row(phi.args[0])
        if op == "not":
            return [not v for v in a]
        if op == "X":
            return a[1:] + [False]
        if op in ("and", "or"):
            b = row(phi.args[1])
            return [x and y if op == "and" else x or y for x, y in zip(a, b)]
        # F p = true U p; G p = not F not p. Strong until includes the witness.
        if op == "F":
            return row(Until(TRUE, phi.args[0]))
        if op == "G":
            return row(Not(Eventually(Not(phi.args[0]))))
        b = row(phi.args[1])
        values = [False] * n
        for i in reversed(range(n)):
            values[i] = b[i] or (a[i] and i + 1 < n and values[i + 1])
        return values

    def explain(phi):
        ok = row(phi)[0]
        if _is_local(phi):
            return (names[0], None) if ok else (None, names[0])
        op, args = phi.op, phi.args
        if op in ("not", "or"):
            return None, None  # No canonical witness for a general Boolean combination.
        if op == "and":
            if ok:
                return None, None
            return explain(next(arg for arg in args if not row(arg)[0]))
        if op == "X":
            return (names[1], None) if ok else (None, names[min(1, n - 1)])
        if op == "G":
            return (None, None) if ok else (None, names[row(args[0]).index(False)])
        if ok:
            return names[row(args[-1]).index(True)], None
        if op == "U" and False in row(args[0]):
            return None, names[row(args[0]).index(False)]
        return None, names[-1]  # Deadline passed without a witness.

    result = (row(formula)[0], *explain(formula))
    row.cache_clear()
    return result
