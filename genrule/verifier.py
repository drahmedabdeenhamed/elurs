# SPDX-License-Identifier: MIT
"""Verifier: scores a candidate rule on the data and against the current rule set."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .data import Dataset
from .reasoner import forward_chain
from .rules import Rule


def predict(rules: Sequence[Rule], facts, target: str) -> bool:
    return target in forward_chain(facts, rules).facts


def accuracy(rules: Sequence[Rule], data: Dataset) -> float:
    if not data.examples:
        return 0.0
    hits = sum(predict(rules, e.facts, data.target) == e.label for e in data.examples)
    return hits / len(data.examples)


def utility(rules: Sequence[Rule], data: Dataset, lam: float = 0.01) -> float:
    """U(R) = Acc(R; D) - lam * Size(R). Conflicts are excluded by construction in phase 0."""
    size = sum(1 + r.size for r in rules)
    return accuracy(rules, data) - lam * size


@dataclass
class Verdict:
    accepted: bool
    reason: str
    support: int = 0
    confidence: float = 0.0
    gain: float = 0.0


@dataclass
class Verifier:
    min_support: int = 3
    min_confidence: float = 0.7
    lam: float = 0.01

    def check(self, rule: Rule, rules: Sequence[Rule], data: Dataset) -> Verdict:
        if rule in rules:
            return Verdict(False, "duplicate")
        if any(l.atom == rule.head for l in rule.body):
            return Verdict(False, "head in body")
        if rule.head != data.target:
            return Verdict(False, "phase 0: head must be the target atom")
        covered = [e for e in data.examples if rule.fires(e.facts)]
        support = len(covered)
        if support < self.min_support:
            return Verdict(False, "low support", support)
        conf = sum(e.label for e in covered) / support
        if conf < self.min_confidence:
            return Verdict(False, "low confidence", support, conf)
        gain = utility(list(rules) + [rule], data, self.lam) - utility(rules, data, self.lam)
        if gain <= 0:
            return Verdict(False, "no utility gain", support, conf, gain)
        return Verdict(True, "ok", support, conf, gain)
