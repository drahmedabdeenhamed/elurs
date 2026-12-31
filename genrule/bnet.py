"""Boolean network models with real logic (truth tables), stripped of names.

    python3 -m genrule.bnet training/bnms/cana --exclude breast --out training/shapes/logic.json

Reads SBML-qual files (via genrule.sbml), GINsim .ginml / .zginml files (logical parameters),
BoolNet .bnet files, and the .cnet truth-table format used by the CANA package
(`.v n`, `.l i name`, then `.n node k in_1 .. in_k` followed by 2^k rows `bits value`).
Each node's function is rewritten as a short DNF (prime implicants), so it is directly a set
of Horn-style rules with negation: AND inside a rule, OR between rules, NOT on literals.

Names are used for nothing but the exclusion check; networks are kept as numbered nodes.
`logic_task` turns one node of one network into a practice task: its DNF is the hidden rule
set, and observations come from noisy runs of the whole network.
"""
from __future__ import annotations

import glob
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .benchmarks import Task
from .data import Dataset, Example
from .rules import Literal, Rule

MAX_TABLE_INPUTS = 10        # wider truth tables are kept as tables, not minimized


@dataclass
class LogicNet:
    source: str                                   # file name, for reporting only
    n: int
    inputs: List[List[int]]                       # node -> regulators (0-based)
    table: List[Dict[Tuple[int, ...], int]]       # node -> {input bits: value}
    dnf: List[Optional[List[List[Tuple[int, bool]]]]]  # node -> rules, or None when too wide / constant


def read_cnet(path: str) -> LogicNet:
    n = 0
    inputs: Dict[int, List[int]] = {}
    table: Dict[int, Dict[Tuple[int, ...], int]] = {}
    cur = None
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith(".v"):
                n = int(line.split()[1])
            elif line.startswith(".n"):
                parts = [int(x) for x in line.split()[1:]]
                cur = parts[0] - 1
                inputs[cur] = [p - 1 for p in parts[2:2 + parts[1]]]
                table[cur] = {}
            elif cur is not None and re.fullmatch(r"[01-]*\s+[01]", line):
                bits, val = line.split()
                k = len(inputs[cur])
                for full in _expand(bits) if k else [""]:
                    table[cur][tuple(int(b) for b in full)] = int(val)
    ins = [inputs.get(v, []) for v in range(n)]
    tab = [table.get(v, {}) for v in range(n)]
    net = LogicNet(os.path.basename(path), n, ins, tab, [None] * n)
    for v in range(n):
        net.dnf[v] = _to_dnf(ins[v], tab[v], v)
    return net


def from_sbml(path: str) -> LogicNet:
    """An SBML-qual model as a numbered network. Multi-valued species (maxLevel > 1) are
    Booleanized the standard way: one variable per threshold, X>=1, X>=2, ...; a level test
    such as X == 2 becomes X>=2 and not X>=3. Each threshold variable is ON when a function
    term with that level or higher holds, or when no term holds and the default reaches it."""
    import xml.etree.ElementTree as ET
    from .sbml import M, NS, Q, SBMLError, dnf, minimize
    root = ET.parse(path).getroot()
    model = root.find("sbml:model", NS)
    maxl = {sp.get(Q + "id"): int(sp.get(Q + "maxLevel", "1")) for sp in model.iter(Q + "qualitativeSpecies")}

    def ge(x, k):
        if k <= 0:
            return ("const", True)
        if k > maxl.get(x, 1):
            return ("const", False)
        return ("lit", f"{x}>={k}", True)

    def neg(e):
        if e[0] == "lit":
            return ("lit", e[1], not e[2])
        if e[0] == "const":
            return ("const", not e[1])
        return ("or" if e[0] == "and" else "and", [neg(a) for a in e[1]])

    def expr(el):
        tag = el.tag.replace(M, "")
        if tag == "math":
            return expr(list(el)[0])
        if tag in ("true", "false"):
            return ("const", tag == "true")
        if tag == "ci":
            return ge(el.text.strip(), 1)
        kids = list(el)
        op, args = kids[0].tag.replace(M, ""), kids[1:]
        if op in ("and", "or"):
            return (op, [expr(a) for a in args])
        if op == "not":
            return neg(expr(args[0]))
        a, b = args
        if a.tag.replace(M, "") == "cn":
            a, b = b, a
            op = {"geq": "leq", "gt": "lt", "leq": "geq", "lt": "gt"}.get(op, op)
        x, k = a.text.strip(), int(float(b.text.strip()))
        if op == "geq":
            return ge(x, k)
        if op == "gt":
            return ge(x, k + 1)
        if op == "lt":
            return neg(ge(x, k))
        if op == "leq":
            return neg(ge(x, k + 1))
        eq = ("and", [ge(x, k), neg(ge(x, k + 1))])
        if op == "eq":
            return eq
        if op == "neq":
            return neg(eq)
        raise SBMLError(f"unsupported MathML operator <{op}>")

    funcs = {}                                           # variable -> DNF terms (None: input)
    for tr in model.iter(Q + "transition"):
        out = [o.get(Q + "qualitativeSpecies") for o in tr.iter(Q + "output")][0]
        d = tr.find(f"{Q}listOfFunctionTerms/{Q}defaultTerm")
        dlev = int(d.get(Q + "resultLevel", "0")) if d is not None else 0
        terms = [(int(ft.get(Q + "resultLevel")), expr(ft.find(M + "math"))) for ft in tr.iter(Q + "functionTerm")]
        for k in range(1, maxl.get(out, 1) + 1):
            parts = [c for r, c in terms if r >= k]
            if dlev >= k:
                parts.append(("and", [neg(c) for _, c in terms]) if terms else ("const", True))
            funcs[f"{out}>={k}"] = minimize(dnf(("or", parts))) if parts else []
    names = [f"{x}>={k}" for x in maxl for k in range(1, maxl[x] + 1)]
    ix = {a: i for i, a in enumerate(names)}
    n = len(names)
    net = LogicNet(os.path.basename(path), n, [[] for _ in range(n)], [{} for _ in range(n)], [None] * n)
    for a, terms in funcs.items():
        v = ix[a]
        if not terms or terms == [frozenset()] or terms == [frozenset({(a, True)})]:
            continue                                     # constant or input (X = X)
        rules = [sorted((ix[x], val) for x, val in t) for t in terms]
        net.dnf[v] = rules
        net.inputs[v] = sorted({x for r in rules for x, _ in r})
    return net


def from_bnet(path: str) -> LogicNet:
    """A BoolNet / PyBoolNet .bnet file: one `target, expression` per line, with ! & | ( ) and the
    constants 0 / 1; '#' starts a comment and a `targets, factors` header line is skipped. Each
    expression is rewritten as a short DNF (prime implicants when it has at most 16 variables).
    Atoms that are never a target are inputs; so are targets whose expression is constant or X = X."""
    funcs: Dict[str, str] = {}
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line or "," not in line:
                continue
            target, expr = (x.strip() for x in line.split(",", 1))
            if target.lower() == "targets":
                continue
            funcs[target] = expr
    return _from_functions(funcs, os.path.basename(path))[0]


def read_bnd(path: str) -> Dict[str, str]:
    """Node -> logic expression, from a MaBoSS .bnd file (`Node X { logic = ...; ... }`)."""
    with open(path, errors="replace") as f:
        text = re.sub(r"//[^\n]*", "", f.read())
    return {m[1]: " ".join(m[2].split()) for m in
            re.finditer(r"\bnode\s+(\w+)\s*\{[^}]*?\blogic\s*=\s*(.*?);", text, re.S | re.I)}


def from_bnd(path: str) -> Tuple[LogicNet, List[str]]:
    """A MaBoSS .bnd model and its node names. `load_folder` does not read this format on purpose:
    the reserved models are kept as .bnd and must never be picked up as training data."""
    return _from_functions(read_bnd(path), os.path.basename(path))


def _from_functions(funcs: Dict[str, str], source: str) -> Tuple[LogicNet, List[str]]:
    from .sbml import dnf, minimize

    def parse(text):
        toks = re.findall(r"[A-Za-z0-9_.\-]+|[!&|()]", text)
        pos = [0]

        def peek():
            return toks[pos[0]] if pos[0] < len(toks) else None

        def take():
            pos[0] += 1
            return toks[pos[0] - 1]

        def neg(e):
            if e[0] == "lit":
                return ("lit", e[1], not e[2])
            if e[0] == "const":
                return ("const", not e[1])
            return ("or" if e[0] == "and" else "and", [neg(a) for a in e[1]])

        def atom():
            t = take()
            if t == "!":
                return neg(atom())
            if t == "(":
                e = disj()
                take()
                return e
            if t in ("0", "1"):
                return ("const", t == "1")
            return ("lit", t, True)

        def conj():
            parts = [atom()]
            while peek() == "&":
                take(); parts.append(atom())
            return parts[0] if len(parts) == 1 else ("and", parts)

        def disj():
            parts = [conj()]
            while peek() == "|":
                take(); parts.append(conj())
            return parts[0] if len(parts) == 1 else ("or", parts)

        e = disj()
        if pos[0] != len(toks):
            raise ValueError(f"cannot parse {text!r}")
        return e

    trees = {t: parse(e) for t, e in funcs.items()}
    names = list(funcs)
    def collect(e):                                      # inputs, in order of first appearance
        if e[0] == "lit" and e[1] not in names:
            names.append(e[1])
        elif e[0] in ("and", "or"):
            for a in e[1]:
                collect(a)
    for t in trees.values():
        collect(t)
    ix = {a: i for i, a in enumerate(names)}
    n = len(names)
    net = LogicNet(source, n, [[] for _ in range(n)], [{} for _ in range(n)], [None] * n)
    for a, tree in trees.items():
        terms = minimize(dnf(tree))
        if not terms or terms == [frozenset()] or terms == [frozenset({(a, True)})]:
            continue                                     # constant or input (X = X)
        rules = [sorted((ix[x], val) for x, val in t) for t in terms]
        v = ix[a]
        net.dnf[v] = rules
        net.inputs[v] = sorted({x for r in rules for x, _ in r})
    return net, names


GINML_MAX_BITS = 14          # threshold variables per GINsim node that are still minimized


def from_ginml(path: str) -> LogicNet:
    """A GINsim model (.ginml, or .zginml, a zip holding GINsim-data/regulatoryGraph.ginml) as a
    numbered network. Reads the logical-parameter format (Thomas parameters): an interaction
    `<edge from to minvalue [maxvalue]>` is active when its source level lies in [minvalue, maxvalue];
    a node takes the value of the `<parameter idActiveInteractions=... val=...>` whose set equals the
    active interactions exactly (a parameter with no interactions covers the case where none is
    active); a set with no parameter gives the `basevalue` attribute, which defaults to 0. Nodes marked input="true", or with no incoming edge, are inputs.
    Multi-valued nodes are Booleanized as in from_sbml (X>=1, X>=2, ...); each threshold is then
    minimized over the threshold variables of its regulators, with impossible combinations (such as
    X>=2 without X>=1) as don't-cares."""
    import itertools
    import xml.etree.ElementTree as ET
    import zipfile
    if path.endswith(".zginml"):
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith("regulatoryGraph.ginml")][0]
            root = ET.fromstring(z.read(name))
    else:
        root = ET.parse(path).getroot()
    graph = root.find("graph")
    if graph is None or graph.get("class") != "regulatory":
        raise ValueError("not a GINsim regulatory graph")
    maxl, base, params, is_input = {}, {}, {}, {}
    for nd in graph.iter("node"):
        x = nd.get("id")
        maxl[x] = int(nd.get("maxvalue", "1"))
        base[x] = int(nd.get("basevalue", "0"))
        is_input[x] = nd.get("input") == "true"
        params[x] = {}
        for pr in nd.findall("parameter"):
            ids = frozenset((pr.get("idActiveInteractions") or "").split())
            params[x][ids] = int(pr.get("val"))
    edges: Dict[str, list] = {x: [] for x in maxl}
    for e in graph.iter("edge"):
        src, eid = e.get("from"), e.get("id")
        if e.get("effects"):                             # GINML 2.2: one edge, several thresholds
            ts = sorted(int(x.split(":")[0]) for x in e.get("effects").split())
            for j, t in enumerate(ts):                   # arc j covers [t_j, t_(j+1) - 1]
                hi = ts[j + 1] - 1 if j + 1 < len(ts) else maxl[src]
                edges[e.get("to")].append((f"{eid}:{j + 1}" if len(ts) > 1 else eid, src, t, hi))
            continue
        hi = e.get("maxvalue")
        hi = maxl[src] if hi in (None, "", "max", "-1") else int(hi)
        edges[e.get("to")].append((eid, src, int(e.get("minvalue", "1")), hi))
    names = [f"{x}>={k}" for x in maxl for k in range(1, maxl[x] + 1)]
    ix = {a: i for i, a in enumerate(names)}
    n = len(names)
    net = LogicNet(os.path.basename(path), n, [[] for _ in range(n)], [{} for _ in range(n)], [None] * n)
    for x in maxl:
        if is_input[x] or not edges[x]:
            continue
        srcs = sorted({src for _, src, _, _ in edges[x]})
        bits = [(s, k) for s in srcs for k in range(1, maxl[s] + 1)]
        if len(bits) > GINML_MAX_BITS:
            continue                                     # too wide: left as an input
        nb = len(bits)
        valid, level = set(), {}
        for lv in itertools.product(*[range(maxl[s] + 1) for s in srcs]):
            at = dict(zip(srcs, lv))
            active = frozenset(i for i, src, lo, hi in edges[x] if lo <= at[src] <= hi)
            m = sum(1 << (nb - 1 - j) for j, (s, k) in enumerate(bits) if at[s] >= k)
            valid.add(m)
            level[m] = params[x].get(active, base[x])
        dc = [m for m in range(2 ** nb) if m not in valid]
        for k in range(1, maxl[x] + 1):
            on = [m for m in valid if level[m] >= k]
            if not on or len(on) == len(valid):
                continue                                 # constant threshold
            rules = [sorted((ix[f"{bits[j][0]}>={bits[j][1]}"], bool(val >> (nb - 1 - j) & 1))
                            for j in range(nb) if not mask >> (nb - 1 - j) & 1)
                     for val, mask in qm(on, nb, dc)]
            v = ix[f"{x}>={k}"]
            if rules == [[(v, True)]]:
                continue                                 # X = X: an input
            net.dnf[v] = rules
            net.inputs[v] = sorted({a for r in rules for a, _ in r})
    return net


def _expand(bits: str) -> List[str]:
    out = [""]
    for b in bits:
        out = [o + c for o in out for c in ("01" if b == "-" else b)]
    return out


def _to_dnf(ins: List[int], tab: Dict, v: int):
    if not ins or v in ins and len(ins) == 1 and tab.get((1,)) == 1 and tab.get((0,)) == 0:
        return None                               # input node (no regulators, or X = X)
    if len(ins) > MAX_TABLE_INPUTS:
        return None
    on = [bits for bits, val in tab.items() if val]
    if not on or len(on) == len(tab) == 2 ** len(ins):
        return None                               # constant
    k = len(ins)
    cover = qm([sum(b << (k - 1 - i) for i, b in enumerate(bits)) for bits in on], k)
    return [sorted((ins[i], bool(val >> (k - 1 - i) & 1)) for i in range(k) if not mask >> (k - 1 - i) & 1)
            for val, mask in cover]


def qm(minterms: List[int], k: int, dc: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """Quine-McCluskey: prime implicants as (value, mask of free bits), then a cover
    (essential primes first, then greedy by most uncovered minterms, fewer literals first).
    `dc` are don't-care points: they may be used to grow implicants but need not be covered."""
    cur = {(m, 0) for m in list(minterms) + list(dc)}
    primes = set()
    while cur:
        nxt, used = set(), set()
        by_mask: Dict[int, List[int]] = {}
        for v, m in cur:
            by_mask.setdefault(m, []).append(v)
        for m, vals in by_mask.items():
            vs = set(vals)
            for v in vals:
                for i in range(k):
                    bit = 1 << i
                    if m & bit or v & bit:
                        continue
                    if v | bit in vs:
                        nxt.add((v, m | bit)); used.add((v, m)); used.add((v | bit, m))
        primes |= cur - used
        cur = nxt
    primes = {p for p in primes if any((x & ~p[1]) == p[0] for x in minterms)}
    def covers(p):
        v, m = p
        return {x for x in minterms if (x & ~m) == v}
    cov = {p: covers(p) for p in primes}
    todo, chosen = set(minterms), []
    for x in minterms:
        ps = [p for p in primes if x in cov[p]]
        if len(ps) == 1 and ps[0] not in chosen:
            chosen.append(ps[0])
    for p in chosen:
        todo -= cov[p]
    while todo:
        p = max(primes, key=lambda p: (len(cov[p] & todo), bin(p[1]).count("1")))
        chosen.append(p); todo -= cov[p]
    return chosen


def gate(rules) -> str:
    """copy / NOT / AND / OR / AND-OR for one node's DNF."""
    lits = [l for r in rules for l in r]
    if len({a for a, _ in lits}) == 1:
        return "NOT" if not lits[0][1] else "copy"
    if len(rules) == 1:
        return "AND"
    if all(len(r) == 1 for r in rules):
        return "OR"
    return "AND-OR"


def _loops(net: LogicNet) -> int:
    from .kgml import _sccs
    adj = [[] for _ in range(net.n)]
    for v, ins in enumerate(net.inputs):
        for u in ins:
            if u != v:
                adj[u].append(v)
    import sys
    sys.setrecursionlimit(max(10000, 4 * net.n))
    return sum(1 for c in _sccs(net.n, adj) if len(c) > 1)


def stats(nets: Sequence[LogicNet]) -> dict:
    gates, body, rules_per = Counter(), Counter(), Counter()
    lits = neg = nodes_not = logic_nodes = wide = loops = 0
    for net in nets:
        loops += _loops(net)
        for v in range(net.n):
            d = net.dnf[v]
            if d is None:
                wide += len(net.inputs[v]) > MAX_TABLE_INPUTS
                continue
            logic_nodes += 1
            gates[gate(d)] += 1
            rules_per[len(d)] += 1
            for r in d:
                body[len(r)] += 1
                lits += len(r)
                neg += sum(1 for _, p in r if not p)
            nodes_not += any(not p for r in d for _, p in r)
    return {"models": len(nets), "nodes": sum(x.n for x in nets), "logic_nodes": logic_nodes,
            "gates": dict(gates), "rules_per_node": dict(sorted(rules_per.items())),
            "literals_per_rule": dict(sorted(body.items())), "negated_literal_share": round(neg / max(1, lits), 3),
            "nodes_using_not": nodes_not, "feedback_loops": loops, "too_wide_to_minimize": wide}


def load_folder(folder: str, exclude: Sequence[str] = ()) -> Tuple[List[LogicNet], List[str]]:
    files = sorted(glob.glob(os.path.join(folder, "*.txt")) + glob.glob(os.path.join(folder, "*.cnet"))
                   + glob.glob(os.path.join(folder, "*.sbml")) + glob.glob(os.path.join(folder, "*.xml"))
                   + glob.glob(os.path.join(folder, "*.ginml")) + glob.glob(os.path.join(folder, "*.zginml"))
                   + glob.glob(os.path.join(folder, "*.bnet")))
    keep, dropped = [], []
    reserved = set()
    ex_file = os.path.join(folder, "EXCLUDE.txt")    # one file name per line; '#' starts a comment
    if os.path.exists(ex_file):
        with open(ex_file) as f:
            reserved = {l.split("#", 1)[0].strip() for l in f} - {""}
    for p in files:
        name = os.path.basename(p).lower()
        if name == "exclude.txt":
            continue
        if os.path.basename(p) in reserved:
            dropped.append(os.path.basename(p) + " (reserved: EXCLUDE.txt)"); continue
        if any(x.lower() in name for x in exclude):
            dropped.append(os.path.basename(p)); continue
        if p.endswith((".xml", ".sbml")):
            with open(p, errors="replace") as f:
                if "sbml-qual" not in f.read().replace("qual/version1", "sbml-qual"):
                    dropped.append(os.path.basename(p) + " (no Boolean logic: not SBML-qual)"); continue
            keep.append(from_sbml(p))
        elif p.endswith(".bnet"):
            keep.append(from_bnet(p))
        elif p.endswith((".ginml", ".zginml")):
            keep.append(from_ginml(p))
        else:
            keep.append(read_cnet(p))
    return keep, dropped


# ---------------------------------------------------------------- practice tasks

def _run(net: LogicNet, rng: random.Random, p_true: float, q: float, sweeps: int = 3) -> List[bool]:
    s = [rng.random() < p_true for _ in range(net.n)]
    for _ in range(sweeps):
        t = list(s)
        for v in range(net.n):
            if not net.inputs[v] or rng.random() <= q:
                continue
            if net.table[v]:
                key = tuple(int(s[u]) for u in net.inputs[v])
                if key in net.table[v]:
                    t[v] = bool(net.table[v][key])
            elif net.dnf[v]:
                t[v] = any(all(s[a] == p for a, p in r) for r in net.dnf[v])
        s = t
    return s


def targets(net: LogicNet, max_body: int = 3, max_atoms: int = 40) -> List[int]:
    return [v for v in range(net.n) if net.dnf[v] and all(len(r) <= max_body for r in net.dnf[v])
            and len(net.dnf[v]) <= 6 and all(a != v for r in net.dnf[v] for a, _ in r)]   # no self-loops


def logic_task(nets: Sequence[LogicNet], rng: random.Random, max_body: int = 3, max_atoms: int = 30,
               n_examples: Optional[int] = None, noise: Optional[float] = None, name: str = "logic") -> Task:
    """One node of a real network as the target. When the network is large, the observed atoms are
    the target's regulators plus nearby nodes (up to max_atoms), so tasks stay the benchmark's size."""
    while True:
        net = rng.choice(nets)
        ts = targets(net, max_body)
        if ts:
            break
    v = rng.choice(ts)
    regs = {a for r in net.dnf[v] for a, _ in r}
    near = set(regs)
    frontier = set(regs)
    while len(near) < max_atoms and frontier:     # widen through regulators of regulators, then targets
        nxt = set()
        for u in frontier:
            nxt |= set(net.inputs[u])
            nxt |= {w for w in range(net.n) if u in net.inputs[w]}
        nxt -= near | {v}
        nxt = set(rng.sample(sorted(nxt), min(len(nxt), max_atoms - len(near))))
        near |= nxt
        frontier = nxt
    near.discard(v)
    order = sorted(near); rng.shuffle(order)
    name_of = {u: f"x{i}" for i, u in enumerate(order)}
    hidden = [Rule(frozenset(Literal(name_of[a], p) for a, p in r), "y") for r in net.dnf[v]]
    negation = any(not l.positive for r in hidden for l in r.body) or rng.random() < 0.2
    n_examples = n_examples or rng.randint(200, 600)
    noise = rng.choice([0.0, 0.0, 0.02, 0.05, 0.1]) if noise is None else noise
    p_true, q = rng.uniform(0.3, 0.6), rng.uniform(0.1, 0.35)
    ex = []
    for _ in range(n_examples):
        s = _run(net, rng, p_true, q)
        label = any(all(s[a] == p for a, p in r) for r in net.dnf[v])
        if rng.random() < noise:
            label = not label
        ex.append(Example(frozenset(name_of[u] for u in near if s[u]), label))
    atoms = tuple(sorted(name_of.values(), key=lambda a: int(a[1:])))
    k = int(0.7 * n_examples)
    return Task(Dataset(atoms, "y", ex[:k]), Dataset(atoms, "y", ex[k:]), hidden, negation, max_body, name)


def logic_suite(nets: Sequence[LogicNet], n: int = 200) -> List[Task]:
    return [logic_task(nets, random.Random(30_000 + s)) for s in range(n)]


def main(argv=None):
    import argparse, json
    ap = argparse.ArgumentParser(description="Gate statistics of truth-table Boolean models (names stripped).")
    ap.add_argument("folder")
    ap.add_argument("--exclude", nargs="*", default=[], help="drop files whose name contains any of these")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    nets, dropped = load_folder(a.folder, a.exclude)
    for d in dropped:
        print(f"excluded: {d}")
    st = stats(nets)
    print(json.dumps(st, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(st, f, indent=1)


if __name__ == "__main__":
    main()
