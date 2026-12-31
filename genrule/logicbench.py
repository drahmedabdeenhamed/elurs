"""Logic benchmark: can the name-blind generator recover a published model's AND/OR/NOT rules?

    python3 -m genrule.logicbench MODEL.bnd --out results/logic_fumia2013

For every node with two or more regulators, the engine gets noisy on/off observations simulated
from the model and a set of candidate regulators, and proposes rules. The generated rule set is
compared with the published function by truth table. Atoms are renamed x0, x1, ... in random
order, so no generator sees a name.

Candidate regulators (conditions):
    all            every node of the model (no arrows given)
    near30         the true regulators plus nearby nodes, 30 in total, as in the training tasks
    arrows         the true regulators only
    arrows_signed  the true regulators and their signs (an activator may only enter as X, an
                   inhibitor only as NOT X)
    arrows_err20   arrows_signed with mistakes: each true arrow is dropped with probability 0.2,
                   and as many draws add a false arrow with a random sign with probability 0.2
Methods:
    learned        the shipped generator, at most 3 conditions per rule
    learned_5      the same weights allowed 5 conditions (exploratory: it was trained with 3)
    greedy         genrule.generators.SoftmaxGenerator at temperature 0
    table          no generator: majority label of each observed row, convention for unseen rows
    convention     no data: any activator turns the node on, any inhibitor blocks it

The reference model must never be used for training, tuning or model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bnet import LogicNet, _run, from_bnd
from .data import Dataset, Example
from .engine import Engine
from .generators import SoftmaxGenerator
from .learned import DEFAULT_WEIGHTS, LearnedGenerator, RuleGenModel
from .verifier import Verifier

# Frozen settings. Recorded in TRAINING_DATA.md before the first scored run.
SETTINGS = dict(n_obs=[50, 200, 400], noise=[0.0, 0.05], seeds=[0, 1, 2, 3, 4], p_true=0.45, q=0.2,
                sweeps=3, min_support=5, min_confidence=0.75, max_steps=30, patience=10,
                near=30, err=0.2, primary=dict(condition="arrows_signed", method="learned", n_obs=200, noise=0.05))
CONDITIONS = ["all", "near30", "arrows", "arrows_signed", "arrows_err20"]

Dnf = List[List[Tuple[int, bool]]]


def evaluate_dnf(dnf: Dnf, cols: Dict[int, np.ndarray], n: int) -> np.ndarray:
    out = np.zeros(n, dtype=bool)
    for term in dnf:
        m = np.ones(n, dtype=bool)
        for a, pos in term:
            m &= cols[a] == pos
        out |= m
    return out


def grid(nodes: Sequence[int]) -> Tuple[Dict[int, np.ndarray], int]:
    n = 1 << len(nodes)
    rows = np.arange(n)
    return {a: (rows >> i & 1).astype(bool) for i, a in enumerate(nodes)}, n


def compare(found: Dnf, truth: Dnf, max_vars: int = 18, seed: int = 0) -> Dict[str, float]:
    """Truth-table comparison over every node either rule set uses. `exact`: same function.
    `balanced`: mean of the agreement on the rows that should be ON and on those that should be OFF."""
    nodes = sorted({a for r in list(found) + list(truth) for a, _ in r})
    if len(nodes) <= max_vars:
        cols, n = grid(nodes)
    else:                                                # too wide to enumerate: random rows
        n = 1 << max_vars
        rng = np.random.default_rng(seed)
        cols = {a: rng.random(n) < 0.5 for a in nodes}
    f, t = evaluate_dnf(found, cols, n), evaluate_dnf(truth, cols, n)
    on = float((f & t).sum() / max(1, t.sum()))
    off = float((~f & ~t).sum() / max(1, (~t).sum()))
    return {"exact": float((f == t).all()), "balanced": (on + off) / 2}


def signs(dnf: Dnf) -> Dict[int, Optional[bool]]:
    """Regulator -> True (activator), False (inhibitor), None (both), from a prime-implicant DNF."""
    s = defaultdict(set)
    for r in dnf:
        for a, p in r:
            s[a].add(p)
    return {a: (next(iter(v)) if len(v) == 1 else None) for a, v in s.items()}


def convention(sg: Dict[int, Optional[bool]]) -> Dnf:
    act = [a for a, p in sg.items() if p is not False]
    inh = [(a, False) for a, p in sg.items() if p is False]
    return [[(a, True)] + inh for a in act] if act else ([inh] if inh else [])


def nearby(net: LogicNet, v: int, regs, rng: random.Random, k: int) -> List[int]:
    near, frontier = set(regs), set(regs)
    while len(near) < k and frontier:
        nxt = set()
        for u in frontier:
            nxt |= set(net.inputs[u]) | {w for w in range(net.n) if u in net.inputs[w]}
        nxt -= near
        nxt = set(rng.sample(sorted(nxt), min(len(nxt), k - len(near))))
        near |= nxt
        frontier = nxt
    return sorted(near)


def candidates(net: LogicNet, v: int, condition: str, rng: random.Random):
    """(candidate nodes, signs or None)."""
    sg = signs(net.dnf[v])
    if condition == "all":
        return list(range(net.n)), None
    if condition == "near30":
        return nearby(net, v, sg, rng, SETTINGS["near"]), None
    if condition == "arrows":
        return sorted(sg), None
    if condition == "arrows_signed":
        return sorted(sg), sg
    out = {a: p for a, p in sg.items() if rng.random() >= SETTINGS["err"]}
    others = [a for a in range(net.n) if a not in sg]
    for a in rng.sample(others, min(len(others), sum(rng.random() < SETTINGS["err"] for _ in sg))):
        out[a] = rng.random() < 0.5
    return sorted(out), out


def generate(method: str, states: np.ndarray, y: np.ndarray, cand: List[int], sg, rng: random.Random,
             model: Optional[RuleGenModel] = None) -> Dnf:
    """Rules as a DNF over node numbers. With signs, an inhibitor X is shown to the generator as
    the atom 'NOT X' and negation is switched off, so every rule respects the signs."""
    if not cand:
        return []
    order = list(cand)
    rng.shuffle(order)
    signed = sg is not None and all(sg[a] is not None for a in cand)
    atoms = tuple(f"x{i}" for i in range(len(order)))
    X = np.stack([~states[:, a] if signed and not sg[a] else states[:, a] for a in order], axis=1)
    data = Dataset(atoms, "y", [Example(frozenset(atoms[i] for i in np.flatnonzero(r)), bool(l)) for r, l in zip(X, y)])
    s = SETTINGS
    if method == "greedy":
        gen = SoftmaxGenerator(max_body=min(3, len(order)), allow_negation=not signed)
    else:
        gen = LearnedGenerator(model, max_body=5 if method == "learned_5" else 3, allow_negation=not signed,
                               min_support=s["min_support"], min_confidence=s["min_confidence"], max_steps=s["max_steps"])
    res = Engine(gen, Verifier(s["min_support"], s["min_confidence"]), max_steps=s["max_steps"], patience=s["patience"]).run(data)
    out = []
    for r in res.rules:
        out.append([(order[int(l.atom[1:])], sg[order[int(l.atom[1:])]] if signed else l.positive) for l in r.body])
    return out


def table(states: np.ndarray, y: np.ndarray, cand: List[int], sg) -> Dnf:
    """One rule per ON row of the observed truth table; unseen rows follow the convention."""
    cols, n = grid(cand)
    guess = evaluate_dnf(convention(sg or {a: True for a in cand}), cols, n)
    idx = sum((states[:, a].astype(int) << i for i, a in enumerate(cand)), np.zeros(len(y), dtype=int))
    tot, on = np.bincount(idx, minlength=n), np.bincount(idx, weights=y, minlength=n)
    val = np.where(tot > 0, on * 2 > tot, guess)
    return [[(a, bool(r >> i & 1)) for i, a in enumerate(cand)] for r in np.flatnonzero(val)]


def simulate(net: LogicNet, seed: int, n: int) -> np.ndarray:
    rng = random.Random(50_000 + seed)
    s = SETTINGS
    return np.array([_run(net, rng, s["p_true"], s["q"], s["sweeps"]) for _ in range(n)], dtype=bool)


def bench_targets(net: LogicNet) -> List[int]:
    return [v for v in range(net.n) if net.dnf[v] and len(net.inputs[v]) >= 2]


def _job(args) -> List[dict]:
    path, weights, seed, vs = args
    net, names = _load(path)
    model = RuleGenModel.load(weights)
    states = simulate(net, seed, max(SETTINGS["n_obs"]))
    out = []
    for v in vs:
        truth = net.dnf[v]
        cols = {a: states[:, a] for a in range(net.n)}
        clean = evaluate_dnf(truth, cols, len(states))
        flip = np.random.default_rng([seed, v]).random(len(states))
        for c in CONDITIONS:
            cand, sg = candidates(net, v, c, random.Random(f"{seed}/{v}/{c}"))
            base = dict(node=names[v], regulators=len(net.inputs[v]), longest_rule=max(map(len, truth)), seed=seed, condition=c)
            if sg is not None:
                out.append({**base, "method": "convention", "n_obs": 0, "noise": 0.0, **compare(convention(sg), truth)})
            methods = ["learned"] + (["learned_5", "greedy", "table"] if c.startswith("arrows") else [])
            for noise in SETTINGS["noise"]:
                y = clean ^ (flip < noise)
                for n in SETTINGS["n_obs"]:
                    for m in methods:
                        t0 = time.time()
                        rng = random.Random(f"{seed}/{v}/{c}/{n}/{noise}")
                        found = (table(states[:n], y[:n], cand, sg) if m == "table"
                                 else generate(m, states[:n], y[:n], cand, sg, rng, model))
                        out.append({**base, "method": m, "n_obs": n, "noise": noise, **compare(found, truth),
                                    "seconds": round(time.time() - t0, 3)})
    return out


def _load(path: str) -> Tuple[LogicNet, List[str]]:
    if path.endswith(".bnd"):
        return from_bnd(path)
    from .bnet import read_cnet
    net = read_cnet(path)
    return net, [f"n{i}" for i in range(net.n)]


def sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def boot(diff: Sequence[float], n: int = 10_000) -> Tuple[float, float]:
    """95% interval of the mean, resampling nodes."""
    d = np.asarray(diff)
    m = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(recs: List[dict]) -> str:
    by = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by[(r["condition"], r["method"], r["n_obs"], r["noise"])][r["node"]].append(r)
    mean = lambda k, f: float(np.mean([np.mean([x[f] for x in rs]) for rs in by[k].values()]))
    nodes = sorted({r["node"] for r in recs})
    n = len(nodes)
    s = SETTINGS
    L = [f"{n} nodes with two or more regulators; {len({r['seed'] for r in recs})} seeds. Exact = share of nodes whose "
         "truth table is reproduced (mean over seeds); balanced = mean agreement on ON rows and OFF rows.", "",
         "| Candidates | Method | Noise | " + " | ".join(f"Exact, {k} obs" for k in s["n_obs"]) + " | "
         + " | ".join(f"Balanced, {k} obs" for k in s["n_obs"]) + " |", "|---" * (3 + 2 * len(s["n_obs"])) + "|"]
    for c in CONDITIONS:
        if (c, "convention", 0, 0.0) in by:
            k = (c, "convention", 0, 0.0)
            L.append(f"| {c} | convention (no data) | - | " + " | ".join([f"{mean(k, 'exact'):.3f}"] * len(s["n_obs"])
                     + [f"{mean(k, 'balanced'):.3f}"] * len(s["n_obs"])) + " |")
        for m in ("learned", "learned_5", "greedy", "table"):
            for z in s["noise"]:
                ks = [(c, m, k, z) for k in s["n_obs"]]
                if ks[0] in by:
                    L.append(f"| {c} | {m} | {z} | " + " | ".join(f"{mean(k, 'exact'):.3f}" for k in ks) + " | "
                             + " | ".join(f"{mean(k, 'balanced'):.3f}" for k in ks) + " |")
    p = s["primary"]
    pk, ck = (p["condition"], p["method"], p["n_obs"], p["noise"]), (p["condition"], "convention", 0, 0.0)
    e = lambda k: {nd: np.mean([x["exact"] for x in rs]) for nd, rs in by[k].items()}
    a, b = e(pk), e(ck)
    d = [a[x] - b[x] for x in nodes]
    lo, hi = boot(d)
    L += ["", f"**Primary comparison** ({p['method']}, {p['condition']}, {p['n_obs']} observations, noise {p['noise']}): exact "
          f"{np.mean(list(a.values())):.3f} against convention {np.mean(list(b.values())):.3f}; difference {np.mean(d):+.3f} "
          f"(95% interval over nodes {lo:+.3f} to {hi:+.3f}).", "",
          "| Regulators | Nodes | Convention | " + " | ".join(f"{m}" for m in ("learned", "learned_5", "greedy", "table")) + " |", "|---" * 7 + "|"]
    size = {r["node"]: r["regulators"] for r in recs}
    for lab, ok in (("2", lambda x: x == 2), ("3-4", lambda x: 3 <= x <= 4), ("5 or more", lambda x: x >= 5)):
        nd = [x for x in nodes if ok(size[x])]
        if nd:
            g = lambda k: np.mean([e(k)[x] for x in nd])
            L.append(f"| {lab} | {len(nd)} | {g(ck):.3f} | " + " | ".join(
                f"{g((p['condition'], m, p['n_obs'], p['noise'])):.3f}" for m in ("learned", "learned_5", "greedy", "table")) + " |")
    return "\n".join(L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Logic benchmark against a published Boolean model.")
    ap.add_argument("model")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)
    t0 = time.time()
    net, names = _load(a.model)
    vs = bench_targets(net)
    jobs = [(a.model, a.weights, s, vs[i::4]) for s in SETTINGS["seeds"] for i in range(4)]
    with ProcessPoolExecutor(a.workers) as ex:
        recs = [r for rs in ex.map(_job, jobs) for r in rs]
    os.makedirs(a.out, exist_ok=True)
    text = summarize(recs)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    man = dict(date=time.strftime("%Y-%m-%d %H:%M %Z"), model=os.path.basename(a.model), model_sha=sha(a.model),
               weights=os.path.basename(a.weights), weights_sha=sha(a.weights), code_sha=sha(__file__), settings=SETTINGS,
               nodes=len(vs), seconds=round(time.time() - t0))
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(text)
    print(f"\n{man['seconds']} s; code {man['code_sha']}, weights {man['weights_sha']}")


if __name__ == "__main__":
    main()
