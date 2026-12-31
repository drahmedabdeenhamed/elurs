"""Nested rules for a gene whose regulators are known (proposal P4, for 5 to 10 regulators).

    result = learn_nested(data, signs={"x0": True, "x1": False})   # activator, inhibitor
    for s in result.steps: print(s)                                # the order and the outcomes
    for r in result.rules: print(r.rule)                           # the same thing as AND/OR/NOT rules

A nested rule checks the regulators one at a time in some order. The first one found in its deciding state
sets the gene ON or OFF. If none is, the gene gets the opposite of the last regulator's outcome.
An activator can only decide ON when it is on, or OFF when it is off; an inhibitor the other way round.

The search is exact: it finds the best of all nested rules, not of a sample.
 - After some regulators have been checked, what is left is a set of combinations in which those regulators
   are fixed. There are at most 3^k such sets (59,049 for 10 regulators), and each is solved once.
 - Best means, in this order:
   1. the fewest observations contradicted;
   2. the shorter rule: the fewest switches between ON and OFF outcomes along the order;
   3. the fewest combinations on which the rule differs from the simple guess (tablelearn.convention_on);
   4. fixed choices: OFF before ON for the first outcome, then the regulators' listed order.
 - Every given regulator is used, even when the observations do not show its effect.
 - A regulator without a sign is tried both as an activator and as an inhibitor.

Nothing is trained and no gene name is used. The rules are marked `uncertain` as in tablelearn.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional

from .data import Dataset
from .rules import Literal, Rule
from .tablelearn import MAX_REGULATORS, TableRule, convention_on

# One number holds the first three criteria. Below an error, the rest adds up to at most
# 9 switches * 4,096 + 1,024 combinations = 37,888, so it can never outweigh one error (65,536).
ERROR, SWITCH = 1 << 16, 1 << 12


@dataclass(frozen=True)
class Step:
    atom: str
    state: bool              # the deciding state: on or off
    outcome: bool            # what the gene becomes when the regulator is in that state

    def __str__(self) -> str:
        return f"if {self.atom} is {'on' if self.state else 'off'}: {'ON' if self.outcome else 'OFF'}"


@dataclass
class NestedResult:
    steps: List[Step]        # in the order they are checked
    default: bool            # the outcome when no step decides
    rules: List[TableRule]   # joined by OR, the same function as the steps
    errors: int              # observations the rule contradicts
    switches: int            # changes between ON and OFF along the steps
    combinations: int
    unseen: int              # combinations never observed


def learn_nested(data: Dataset, signs: Optional[Dict[str, Optional[bool]]] = None) -> NestedResult:
    """`signs`: regulator -> True (activator), False (inhibitor), None or missing (unknown)."""
    atoms = list(data.atoms)
    k = len(atoms)
    if not 1 <= k <= MAX_REGULATORS:
        raise ValueError(f"the nested rule needs 1 to {MAX_REGULATORS} regulators, got {k}")
    sg = [(signs or {}).get(a) for a in atoms]
    total, on = [0] * (1 << k), [0] * (1 << k)
    for e in data.examples:                              # bit i of a row = regulator i is on
        row = sum(1 << i for i, a in enumerate(atoms) if a in e.facts)
        total[row] += 1
        on[row] += bool(e.label)

    # moves[i][outcome] = the states of regulator i that may decide that outcome
    moves = [{b: [s == b] if s is not None else [True, False] for b in (False, True)} for s in sg]

    # A set of combinations is a k-digit number in base 3: digit 0 = off, 1 = on, 2 = not checked yet.
    # Fixing a digit gives a smaller number, so counting upward meets every part before the whole.
    weight = [3 ** (k - 1 - i) for i in range(k)]
    size = 3 ** k
    cost = {b: [0] * size for b in (False, True)}        # of answering b on the whole set
    best = {b: [0] * size for b in (False, True)}        # of the best rule whose first outcome is b
    pick = {b: [None] * size for b in (False, True)}     # its first step: (regulator, deciding state)
    for code, digits in enumerate(product((0, 1, 2), repeat=k)):
        free = [i for i in range(k) if digits[i] == 2]
        if not free:
            row = sum(1 << i for i in range(k) if digits[i])
            guess = convention_on(row, sg)
            cost[True][code] = (total[row] - on[row]) * ERROR + (not guess)
            cost[False][code] = on[row] * ERROR + guess
            continue
        w = weight[free[0]]
        for b in (False, True):
            cost[b][code] = cost[b][code - w] + cost[b][code - 2 * w]
        for b in (False, True):
            low, choice = None, None
            for i in free:
                w = weight[i]
                for state in moves[i][b]:
                    decided, rest = (code - w, code - 2 * w) if state else (code - 2 * w, code - w)
                    c = cost[b][decided]
                    if len(free) == 1:
                        c += cost[not b][rest]
                    else:
                        c += min(best[b][rest], best[not b][rest] + SWITCH)
                    if low is None or c < low:
                        low, choice = c, (i, state)
            best[b][code], pick[b][code] = low, choice

    code = size - 1
    b = best[True][code] < best[False][code]
    errors = best[b][code] // ERROR
    steps: List[Step] = []
    while True:
        i, state = pick[b][code]
        steps.append(Step(atoms[i], state, b))
        if len(steps) == k:
            break
        code -= 2 * weight[i] if state else weight[i]    # go on with the regulator in its other state
        if best[not b][code] + SWITCH < best[b][code]:
            b = not b
    return NestedResult(steps, not b, _as_rules(steps, atoms, data.target, total, on), errors,
                        sum(p.outcome != q.outcome for p, q in zip(steps, steps[1:])), 1 << k, total.count(0))


def _as_rules(steps: List[Step], atoms: List[str], target: str, total: List[int], on: List[int]) -> List[TableRule]:
    """One rule per ON step: its regulator is in the deciding state and no earlier OFF step decides.
    When the last step says OFF, one more rule: no OFF step decides."""
    bodies, blocked = [], []
    for s in steps:
        if s.outcome:
            bodies.append(blocked + [Literal(s.atom, s.state)])
        else:
            blocked = blocked + [Literal(s.atom, not s.state)]
    if not steps[-1].outcome:
        bodies.append(blocked)
    bit = {a: 1 << i for i, a in enumerate(atoms)}
    rules = []
    for body in bodies:
        rows = [r for r in range(len(total)) if all(bool(r & bit[l.atom]) == l.positive for l in body)]
        rules.append(TableRule(Rule(frozenset(body), target), sum(total[r] for r in rows), sum(on[r] for r in rows),
                               len(rows), sum(total[r] == 0 for r in rows)))
    rules.sort(key=lambda r: (-r.on, str(r.rule)))
    return rules
