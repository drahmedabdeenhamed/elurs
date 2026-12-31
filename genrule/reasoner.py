# SPDX-License-Identifier: MIT
"""Deduction: forward chaining to a fixed point, with a derivation trace."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Sequence

from .rules import Rule


@dataclass
class Closure:
    facts: FrozenSet[str]
    trace: Dict[str, Rule] = field(default_factory=dict)  # derived atom -> rule that first derived it

    def explain(self, atom: str) -> List[str]:
        """Derivation chain for an atom, outermost step last."""
        if atom not in self.trace:
            return [f"{atom} (given)"] if atom in self.facts else []
        rule = self.trace[atom]
        steps: List[str] = []
        for lit in sorted(rule.body):
            if lit.positive:
                steps.extend(s for s in self.explain(lit.atom) if s not in steps)
        steps.append(str(rule))
        return steps


def forward_chain(facts: Iterable[str], rules: Sequence[Rule], max_iter: int = 1000) -> Closure:
    """Apply rules until no new atom is derived.

    Negated body literals use negation-as-failure against the current fact set.
    Phase 0 assumes negation only on input atoms (never on derived heads), which
    keeps the result order-independent.
    """
    current = set(facts)
    trace: Dict[str, Rule] = {}
    for _ in range(max_iter):
        new = {r.head for r in rules if r.head not in current and r.fires(current)}
        if not new:
            break
        for r in rules:
            if r.head in new and r.head not in trace and r.fires(current):
                trace[r.head] = r
        current |= new
    return Closure(frozenset(current), trace)
