# SPDX-License-Identifier: MIT
"""Practice tasks shaped like signalling pathways, with no names from any real network.

A random signed network is grown to match a shape file from genrule.kgml (fan-in, fan-out,
cascade depth, inhibition share, loops, complexes). Each node's update follows the usual
conventions, since KGML does not say AND or OR: a complex needs all its members (AND),
alternative activators each suffice (OR), or, with probability p_and, two activators are
required together (both readings are sampled); any inhibitor switches the node off.
So `A, B -> T` and `C -| T` become the rules  A & ~C -> T  and  B & ~C -> T.

A task picks one node as the target. Observed states come from noisy runs of the whole
network, so upstream nodes are correlated with the target the way they are in real data,
and the generator has to find the direct regulators rather than the cascade above them.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .benchmarks import Task
from .data import Dataset, Example
from .rules import Literal, Rule


def _draw(rng: random.Random, dist: Dict) -> int:
    ks = [int(k) for k in dist]
    return rng.choices(ks, weights=[dist[k] if k in dist else dist[str(k)] for k in ks])[0]


@dataclass
class Network:
    n: int
    regs: List[List[Tuple[int, int]]]          # node -> [(regulator, sign)]
    rules: List[List[List[Tuple[int, bool]]]]  # node -> DNF: list of bodies of (node, positive)


def grow(shape: dict, rng: random.Random, n: Optional[int] = None, p_and: float = 0.5) -> Network:
    n = n or rng.randint(10, 30)
    frac_src = shape["sources"] / max(1, shape["nodes"])
    n_src = max(1, round(n * frac_src * rng.uniform(0.7, 1.5)))
    p_inh = shape["inhibition_share"]
    p_loop = shape["nodes_in_loops"] / max(1, shape["nodes"])
    complex_rate = sum(shape["complex_sizes"].values()) / max(1, shape["nodes"]) if shape["complex_sizes"] else 0
    fan_in = shape["fan_in"]
    tau = rng.uniform(1.5, 4.0)                 # small tau: regulators are recent nodes, long cascades
    outdeg = [0] * n
    regs: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for v in range(n_src, n):
        k = min(_draw(rng, fan_in), v)
        cand = list(range(v))
        chosen = set()
        while len(chosen) < k:
            w = [0 if j in chosen else (outdeg[j] + 1) * math.exp(-(v - 1 - j) / tau) for j in cand]
            j = rng.choices(cand, weights=w)[0]
            chosen.add(j)
        for j in chosen:
            regs[v].append((j, -1 if rng.random() < p_inh else 1))
            outdeg[j] += 1
    for v in range(n_src, n):                    # feedback: an edge from a later node back up the cascade
        if rng.random() < p_loop / 2 and v + 1 < n:
            u = rng.randrange(v + 1, n)
            if all(r != u for r, _ in regs[v]):
                regs[v].append((u, -1 if rng.random() < max(p_inh, 0.3) else 1))
    rules: List[List[List[Tuple[int, bool]]]] = [[] for _ in range(n)]
    for v in range(n_src, n):
        act = [r for r, s in regs[v] if s > 0]
        inh = [(r, False) for r, s in regs[v] if s < 0]
        clauses: List[List[int]] = [[a] for a in act]
        if len(act) >= 2 and (rng.random() < p_and or rng.random() < complex_rate):
            a, b = rng.sample(act, 2)
            clauses = [c for c in clauses if c[0] not in (a, b)] + [[a, b]]
        rules[v] = [[(a, True) for a in c] + inh for c in clauses] or ([inh] if inh else [])
    return Network(n, regs, rules)


def _fires(body, state) -> bool:
    return all(state[a] == pos for a, pos in body)


def sample_states(net: Network, rng: random.Random, m: int, p_true: float, q: float) -> List[List[bool]]:
    """Noisy synchronous runs: random start, then three sweeps where each node follows its rule
    with probability 1-q. Sources stay random."""
    out = []
    for _ in range(m):
        s = [rng.random() < p_true for _ in range(net.n)]
        for _ in range(3):
            t = list(s)
            for v in range(net.n):
                if net.rules[v] and rng.random() > q:
                    t[v] = any(_fires(b, s) for b in net.rules[v])
            s = t
        out.append(s)
    return out


def make_pathway_task(shape: dict, rng: random.Random, max_body: int = 3, n_examples: Optional[int] = None,
                      noise: Optional[float] = None, name: str = "pathway") -> Task:
    for _ in range(200):
        net = grow(shape, rng)
        targets = [v for v in range(net.n) if net.rules[v] and all(len(b) <= max_body for b in net.rules[v])]
        if targets:
            break
    v = rng.choice(targets)
    others = [u for u in range(net.n) if u != v]
    order = others[:]; rng.shuffle(order)                   # atom names carry no position
    name_of = {u: f"x{i}" for i, u in enumerate(order)}
    atoms = tuple(name_of[u] for u in others)
    atoms = tuple(sorted(atoms, key=lambda a: int(a[1:])))
    hidden = [Rule(frozenset(Literal(name_of[a], pos) for a, pos in b), "y") for b in net.rules[v]]
    negation = any(not l.positive for r in hidden for l in r.body) or rng.random() < 0.2
    n_examples = n_examples or rng.randint(200, 600)
    noise = rng.choice([0.0, 0.0, 0.02, 0.05, 0.1]) if noise is None else noise
    states = sample_states(net, rng, n_examples, rng.uniform(0.3, 0.6), rng.uniform(0.1, 0.35))
    ex = []
    for s in states:
        facts = frozenset(name_of[u] for u in others if s[u])
        label = any(_fires(b, s) for b in net.rules[v])
        if rng.random() < noise:
            label = not label
        ex.append(Example(facts, label))
    k = int(0.7 * n_examples)
    mb = max(1, max(len(b) for b in net.rules[v]))
    return Task(Dataset(atoms, "y", ex[:k]), Dataset(atoms, "y", ex[k:]), hidden, negation, max(mb, max_body), name)


def load_shape(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def pathway_suite(shape: dict, seeds=range(40)) -> List[Task]:
    """Held-out pathway-shaped tasks; seeds start at 20_000, apart from training seeds."""
    return [make_pathway_task(shape, random.Random(20_000 + s), name="pathway") for s in seeds]
