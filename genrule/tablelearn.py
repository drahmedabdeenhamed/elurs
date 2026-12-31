"""Rules for a gene whose regulators are known, by way of a lookup table.

    result = learn_table(data, signs={"x0": True, "x1": False})   # activator, inhibitor
    for r in result.rules: print(r.rule, "guess" if r.uncertain else "")

`data` holds the regulators as its atoms and the gene as its target. The steps:
 1. List every on/off combination of the regulators.
 2. Give each combination the majority label of its observations (a tie counts as OFF).
 3. A combination nobody observed gets the convention's answer: ON when some activator is on
    and no inhibitor is. A regulator without a sign counts as an activator here.
 4. Shorten the table into AND/OR/NOT rules (genrule.bnet.qm). The rules say exactly what the table says.

Nothing is trained and no gene name is used. A rule is marked `uncertain` when at least one combination
it covers was never observed. Use the trained generator (genrule.learned) when the regulators are unknown.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .bnet import qm
from .data import Dataset
from .rules import Literal, Rule

MAX_REGULATORS = 10          # 1,024 combinations


@dataclass
class TableRule:
    rule: Rule
    observations: int        # observations the rule applies to
    on: int                  # of those, how many had the gene ON
    combinations: int        # combinations the rule covers
    unseen: int              # of those, how many were never observed

    @property
    def uncertain(self) -> bool:
        return self.unseen > 0


@dataclass
class TableResult:
    rules: List[TableRule]   # joined by OR; none = always OFF, a rule with an empty body = always ON
    combinations: int
    unseen: int              # combinations filled in by the convention, ON or OFF


def convention_on(row: int, signs: List[Optional[bool]]) -> bool:
    """Any activator turns the gene on, any inhibitor blocks it; with inhibitors only, ON unless one is on."""
    inhibited = any(s is False and row >> i & 1 for i, s in enumerate(signs))
    activators = [i for i, s in enumerate(signs) if s is not False]
    return not inhibited and (not activators or any(row >> i & 1 for i in activators))


def learn_table(data: Dataset, signs: Optional[Dict[str, Optional[bool]]] = None) -> TableResult:
    """`signs`: regulator -> True (activator), False (inhibitor), None or missing (unknown)."""
    atoms = list(data.atoms)
    k = len(atoms)
    if not 1 <= k <= MAX_REGULATORS:
        raise ValueError(f"the lookup table needs 1 to {MAX_REGULATORS} regulators, got {k}")
    sg = [(signs or {}).get(a) for a in atoms]
    total, on = [0] * (1 << k), [0] * (1 << k)
    for e in data.examples:                              # bit i of a row = regulator i is on
        row = sum(1 << i for i, a in enumerate(atoms) if a in e.facts)
        total[row] += 1
        on[row] += bool(e.label)
    is_on = [2 * o > t if t else convention_on(r, sg) for r, (t, o) in enumerate(zip(total, on))]
    rules = []
    for value, free in qm([r for r, x in enumerate(is_on) if x], k):
        rows = [r for r in range(1 << k) if r & ~free == value]
        body = frozenset(Literal(atoms[i], bool(value >> i & 1)) for i in range(k) if not free >> i & 1)
        rules.append(TableRule(Rule(body, data.target), sum(total[r] for r in rows), sum(on[r] for r in rows),
                               len(rows), sum(total[r] == 0 for r in rows)))
    rules.sort(key=lambda r: (-r.on, str(r.rule)))
    return TableResult(rules, 1 << k, total.count(0))
