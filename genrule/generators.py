# SPDX-License-Identifier: MIT
"""Generators: anything with propose(context) -> Rule | STOP.

Phase 0 ships two non-learned generators that fix the interface and give baselines:
  RandomGenerator   - uniform over valid rules (the floor)
  SoftmaxGenerator  - scores every candidate rule against the residual errors in
                      the context and samples with a temperature; temperature=0
                      is greedy argmax decoding.
Learned generators plug in here too; the Phase 1 LLM generator lives in llm.py.
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Set, Union

from .data import Dataset, Example
from .rules import STOP, Literal, Rule, _Stop


@dataclass
class Context:
    """Everything the generator conditions on at step t: c_t = (D, F_t, R_<t)."""
    data: Dataset
    rules: List[Rule]
    false_negatives: List[Example]   # positives the current closure does not derive
    false_positives: List[Example]   # negatives the current closure wrongly derives
    rejected: Set[Rule] = field(default_factory=set)
    step: int = 0
    rejection_reasons: Dict[Rule, str] = field(default_factory=dict)  # rejected rule -> verifier's reason


Proposal = Union[Rule, _Stop]


class Generator(Protocol):
    def propose(self, ctx: Context) -> Proposal: ...


def candidate_rules(atoms: Sequence[str], head: str, max_body: int, allow_negation: bool = True) -> List[Rule]:
    lits = [Literal(a, True) for a in atoms]
    if allow_negation:
        lits += [Literal(a, False) for a in atoms]
    out: List[Rule] = []
    for k in range(1, max_body + 1):
        for combo in itertools.combinations(lits, k):
            if len({l.atom for l in combo}) < k:  # a & ~a
                continue
            out.append(Rule(frozenset(combo), head))
    return out


@dataclass
class RandomGenerator:
    max_body: int = 2
    allow_negation: bool = True
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def propose(self, ctx: Context) -> Proposal:
        if not ctx.false_negatives:
            return STOP
        atoms = list(ctx.data.atoms)
        k = self.rng.randint(1, min(self.max_body, len(atoms)))
        body = frozenset(
            Literal(a, (not self.allow_negation) or self.rng.random() < 0.7)
            for a in self.rng.sample(atoms, k)
        )
        return Rule(body, ctx.data.target)


@dataclass
class SoftmaxGenerator:
    """Covering-style scorer + temperature sampling over the full rule vocabulary."""
    max_body: int = 2
    temperature: float = 0.0
    allow_negation: bool = True
    neg_weight: float = 2.0
    length_penalty: float = 0.5
    seed: Optional[int] = None
    _vocab: Optional[List[Rule]] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def score(self, rule: Rule, ctx: Context) -> float:
        newly = sum(rule.fires(e.facts) for e in ctx.false_negatives)
        if newly == 0:
            return -math.inf
        wrong = sum(rule.fires(e.facts) for e in ctx.data.examples if not e.label)
        return newly - self.neg_weight * wrong - self.length_penalty * rule.size

    def propose(self, ctx: Context) -> Proposal:
        if not ctx.false_negatives:
            return STOP
        if self._vocab is None:
            self._vocab = candidate_rules(ctx.data.atoms, ctx.data.target, self.max_body, self.allow_negation)
        scored = [(self.score(r, ctx), r) for r in self._vocab if r not in ctx.rejected and r not in ctx.rules]
        scored = [(s, r) for s, r in scored if s > 0]
        if not scored:
            return STOP
        if self.temperature <= 0:
            return max(scored, key=lambda sr: (sr[0], -sr[1].size, str(sr[1])))[1]
        top = max(s for s, _ in scored)
        weights = [math.exp((s - top) / self.temperature) for s, _ in scored]
        return self.rng.choices([r for _, r in scored], weights=weights, k=1)[0]
