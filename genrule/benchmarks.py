# SPDX-License-Identifier: MIT
"""Planted-rules benchmark: a hidden rule set labels random observations; can we recover it?"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

from .data import Dataset, Example
from .reasoner import forward_chain
from .rules import Literal, Rule
from .verifier import accuracy


def planted(n_atoms: int = 12, n_rules: int = 3, max_body: int = 2, n_examples: int = 400,
            noise: float = 0.0, p_true: float = 0.5, negation: bool = False,
            target: str = "y", seed: int = 0):
    rng = random.Random(seed)
    atoms = tuple(f"x{i}" for i in range(n_atoms))
    hidden: List[Rule] = []
    while len(hidden) < n_rules:
        k = rng.randint(1, max_body) if max_body > 1 else 1
        k = max(k, 2) if max_body >= 2 else k  # avoid trivial single-atom rules when possible
        body = frozenset(Literal(a, (not negation) or rng.random() < 0.7) for a in rng.sample(atoms, k))
        r = Rule(body, target)
        if r not in hidden:
            hidden.append(r)
    examples = []
    for _ in range(n_examples):
        facts = frozenset(a for a in atoms if rng.random() < p_true)
        label = target in forward_chain(facts, hidden).facts
        if rng.random() < noise:
            label = not label
        examples.append(Example(facts, label))
    return Dataset(atoms, target, examples), hidden


def recovery(found: Sequence[Rule], hidden: Sequence[Rule]) -> Dict[str, float]:
    f, h = set(found), set(hidden)
    tp = len(f & h)
    return {"precision": tp / len(f) if f else 0.0, "recall": tp / len(h) if h else 0.0}


def evaluate(found: Sequence[Rule], hidden: Sequence[Rule], test: Dataset) -> Dict[str, float]:
    out = recovery(found, hidden)
    out["test_accuracy"] = accuracy(found, test)
    out["n_rules"] = len(found)
    out["mean_body"] = sum(r.size for r in found) / len(found) if found else 0.0
    return out


# ---------------------------------------------------------------- random tasks (training and the hard suite)

@dataclass
class Task:
    train: Dataset
    test: Dataset
    hidden: List[Rule]
    negation: bool
    max_body: int
    name: str = ""


def make_task(rng: random.Random, n_atoms=None, n_rules=None, max_body=None, noise=None,
              negation=None, n_examples=None, p_true=None, target="y", name="") -> Task:
    n_atoms = n_atoms or rng.randint(6, 30)
    max_body = max_body or rng.randint(1, 3)
    n_rules = n_rules or rng.randint(1, 4)
    noise = rng.choice([0.0, 0.0, 0.02, 0.05, 0.1]) if noise is None else noise
    negation = rng.random() < 0.4 if negation is None else negation
    n_examples = n_examples or rng.randint(200, 600)
    p_true = p_true or rng.uniform(0.3, 0.6)
    atoms = tuple(f"x{i}" for i in range(n_atoms))
    hidden: List[Rule] = []
    tries = 0
    while len(hidden) < n_rules and tries < 100:
        tries += 1
        k = rng.randint(1, max_body)
        body = frozenset(Literal(a, (not negation) or rng.random() < 0.7) for a in rng.sample(atoms, min(k, n_atoms)))
        r = Rule(body, target)
        if r not in hidden and not any(h.body <= r.body or r.body <= h.body for h in hidden):
            hidden.append(r)
    ex = []
    for _ in range(n_examples):
        facts = frozenset(a for a in atoms if rng.random() < p_true)
        label = any(r.fires(facts) for r in hidden)
        if rng.random() < noise:
            label = not label
        ex.append(Example(facts, label))
    k = int(0.7 * n_examples)
    return Task(Dataset(atoms, target, ex[:k]), Dataset(atoms, target, ex[k:]), hidden, negation, max(max_body, 1), name)



SUITE = {
    # name: make_task kwargs (fixed shape; the seed varies the rules and data)
    "planted-12x2":      dict(n_atoms=12, n_rules=3, max_body=2, noise=0.05, negation=False, n_examples=600),
    "wide-30x3":         dict(n_atoms=30, n_rules=3, max_body=3, noise=0.05, negation=False, n_examples=600),
    "negation-15x2":     dict(n_atoms=15, n_rules=3, max_body=2, noise=0.05, negation=True, n_examples=600),
    "noisy-15x2":        dict(n_atoms=15, n_rules=3, max_body=2, noise=0.15, negation=False, n_examples=600),
    "many-rules-20x2":   dict(n_atoms=20, n_rules=6, max_body=2, noise=0.02, negation=False, n_examples=800),
}


def hard_suite(seeds=range(5), families=None) -> List[Task]:
    """Held-out benchmark tasks. Seeds start at 10_000 so they never coincide with training tasks."""
    out = []
    for name, kw in SUITE.items():
        if families and name not in families:
            continue
        for s in seeds:
            out.append(make_task(random.Random(10_000 + 97 * s + sum(map(ord, name))), name=name, **kw))
    return out
