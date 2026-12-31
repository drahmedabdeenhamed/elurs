# SPDX-License-Identifier: MIT
"""Extract rules from Boolean network models in SBML-qual. Stdlib only.

    python3 -m genrule.sbml model.sbml --names qualified_graph.json --out extracted/

Each qualitative species X has an update function f_X (a transition): X is set to the
function term's result level when its MathML condition holds, otherwise to the default.
For Boolean models (max level 1) we rewrite f_X in disjunctive normal form; every
conjunction becomes one engine rule  c1 & ~c2 & ... -> X , read as

    "X is ON at the next step if, in the current state, c1 is ON and c2 is OFF and ..."

Rules for one node are alternatives (any one is enough). Each extracted rule set is
checked against the original MathML on every assignment of its inputs (truth table).

Node kinds:
    input     f_X = X (keeps its value; set it from outside, e.g. a drug)
    constant  no condition, only a default level (always ON or always OFF)
    rule      everything else
Names come from a qualified graph (JSON with nodes: id, match_terms, facets.entity/role).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .rules import Literal, Rule

NS = {"sbml": "http://www.sbml.org/sbml/level3/version1/core",
      "qual": "http://www.sbml.org/sbml/level3/version1/qual/version1",
      "m": "http://www.w3.org/1998/Math/MathML"}
Q = "{%s}" % NS["qual"]
M = "{%s}" % NS["m"]

# Boolean expressions: ("lit", atom, value) | ("and", [..]) | ("or", [..]) | ("const", bool)
Expr = tuple


class SBMLError(ValueError):
    pass


# ---------------------------------------------------------------- MathML -> expression

def _mathml(el) -> Expr:
    tag = el.tag.replace(M, "")
    if tag == "math":
        kids = list(el)
        if len(kids) != 1:
            raise SBMLError("math element must hold one expression")
        return _mathml(kids[0])
    if tag == "true":
        return ("const", True)
    if tag == "false":
        return ("const", False)
    if tag == "ci":                                   # bare variable: X means X == 1 (max level 1)
        return ("lit", el.text.strip(), True)
    if tag != "apply":
        raise SBMLError(f"unsupported MathML element <{tag}>")
    kids = list(el)
    op, args = kids[0].tag.replace(M, ""), kids[1:]
    if op in ("and", "or"):
        return (op, [_mathml(a) for a in args])
    if op == "not":
        return _negate(_mathml(args[0]))
    if op in ("eq", "neq", "geq", "gt", "leq", "lt"):
        a, b = args
        ta, tb = a.tag.replace(M, ""), b.tag.replace(M, "")
        if ta == "cn" and tb == "ci":                 # 1 == X  ->  X == 1 (flip the comparison)
            a, b, ta, tb = b, a, tb, ta
            op = {"geq": "leq", "gt": "lt", "leq": "geq", "lt": "gt"}.get(op, op)
        if ta != "ci" or tb != "cn":
            raise SBMLError("comparisons must be between a species and a number")
        name, k = a.text.strip(), int(float(b.text.strip()))
        # Boolean species take values 0/1: turn each comparison into 'X is ON' / 'X is OFF' / constant
        on = {"eq": {1: True, 0: False}, "neq": {1: False, 0: True},
              "geq": {1: True, 0: None}, "gt": {0: True, 1: "F"},
              "leq": {0: False, 1: None}, "lt": {1: False, 0: "F"}}[op].get(k, "F")
        if on is None:
            return ("const", True)
        if on == "F":
            return ("const", False)
        return ("lit", name, on)
    raise SBMLError(f"unsupported MathML operator <{op}>")


def _negate(e: Expr) -> Expr:
    if e[0] == "lit":
        return ("lit", e[1], not e[2])
    if e[0] == "const":
        return ("const", not e[1])
    return ("or" if e[0] == "and" else "and", [_negate(a) for a in e[1]])


def evaluate(e: Expr, state: Dict[str, bool]) -> bool:
    if e[0] == "lit":
        return state[e[1]] == e[2]
    if e[0] == "const":
        return e[1]
    vals = (evaluate(a, state) for a in e[1])
    return all(vals) if e[0] == "and" else any(vals)


def atoms_of(e: Expr) -> List[str]:
    if e[0] == "lit":
        return [e[1]]
    if e[0] == "const":
        return []
    out: List[str] = []
    for a in e[1]:
        out += [x for x in atoms_of(a) if x not in out]
    return out


# ---------------------------------------------------------------- DNF

Term = FrozenSet[Tuple[str, bool]]


def dnf(e: Expr) -> List[Term]:
    """Disjunctive normal form as a list of terms (sets of (atom, value)), simplified:
    contradictory terms dropped, duplicates removed, absorbed terms (supersets) removed."""
    if e[0] == "lit":
        terms = [frozenset({(e[1], e[2])})]
    elif e[0] == "const":
        terms = [frozenset()] if e[1] else []
    elif e[0] == "or":
        terms = [t for a in e[1] for t in dnf(a)]
    else:
        terms = [frozenset()]
        for a in e[1]:
            terms = [t | u for t in terms for u in dnf(a)]
            terms = [t for t in terms if not any((x, not v) in t for x, v in t)]
    terms = list(dict.fromkeys(terms))
    return [t for t in terms if not any(u < t for u in terms)]


def _consensus(t: Term, u: Term) -> Optional[Term]:
    """Consensus of two cubes when they clash on exactly one variable: (A & x) | (B & ~x) -> A & B."""
    clash = [a for a, v in t if (a, not v) in u]
    if len(clash) != 1:
        return None
    x = clash[0]
    return frozenset(l for l in t | u if l[0] != x)


def minimize(terms: List[Term], max_vars: int = 16) -> List[Term]:
    """A short equivalent DNF: all prime implicants by iterated consensus, then a cover of the
    function's true points (essential primes first, then greedy by coverage, shorter first).
    Returns the input unchanged when the function has more than max_vars variables."""
    vars_ = sorted({a for t in terms for a, _ in t})
    if len(vars_) > max_vars or not terms:
        return terms
    primes = set(terms)
    changed = True
    while changed:
        changed = False
        cur = list(primes)
        for i, t in enumerate(cur):
            for u in cur[i + 1:]:
                c = _consensus(t, u)
                if c is not None and not any(p <= c for p in primes):
                    primes = {p for p in primes if not c <= p} | {c}
                    changed = True
        primes = {p for p in primes if not any(q < p for q in primes)}
    idx = {a: i for i, a in enumerate(vars_)}

    def points(t: Term):
        free = [a for a in vars_ if all(a != b for b, _ in t)]
        base = 0
        for a, v in t:
            base |= int(v) << idx[a]
        for bits in itertools.product((0, 1), repeat=len(free)):
            m = base
            for a, b in zip(free, bits):
                m |= b << idx[a]
            yield m

    cover = {p: set(points(p)) for p in primes}
    todo = set().union(*cover.values())
    chosen: List[Term] = []
    for m in list(todo):                                    # essential primes
        owners = [p for p in cover if m in cover[p]]
        if len(owners) == 1 and owners[0] not in chosen:
            chosen.append(owners[0])
    for p in chosen:
        todo -= cover[p]
    while todo:
        p = max(cover, key=lambda q: (len(cover[q] & todo), -len(q), sorted(q)))
        chosen.append(p)
        todo -= cover[p]
    return sorted(chosen, key=lambda t: (len(t), sorted(t)))


# ---------------------------------------------------------------- model

@dataclass
class Node:
    id: str
    kind: str = "rule"                    # rule | input | constant
    expr: Optional[Expr] = None           # condition for ON (already combined with default)
    terms: List[Term] = field(default_factory=list)
    constant_value: Optional[bool] = None
    name: str = ""                        # readable name
    synonyms: List[str] = field(default_factory=list)
    role: str = ""                        # from the qualified graph: model / drug / output
    verified: Optional[bool] = None

    @property
    def rules(self) -> List[Rule]:
        return [Rule(frozenset(Literal(a, v) for a, v in t), self.id) for t in self.terms]

    @property
    def inputs(self) -> List[str]:
        return atoms_of(self.expr) if self.expr is not None else []


@dataclass
class BooleanModel:
    id: str
    nodes: Dict[str, Node]
    source: str = ""

    @property
    def rules(self) -> List[Rule]:
        return [r for n in self.nodes.values() for r in n.rules]

    def name(self, atom: str) -> str:
        n = self.nodes.get(atom)
        return n.name if n and n.name else atom


def read_sbml(path: str, minimal: bool = True) -> BooleanModel:
    """Read a Boolean SBML-qual model. minimal=True rewrites each update function as a short
    equivalent rule set (prime implicants); False keeps the DNF as the file writes it."""
    root = ET.parse(path).getroot()
    model = root.find("sbml:model", NS)
    if model is None:
        raise SBMLError(f"{path}: no <model>")
    nodes: Dict[str, Node] = {}
    for sp in model.iter(Q + "qualitativeSpecies"):
        sid = sp.get(Q + "id")
        if int(sp.get(Q + "maxLevel", "1")) > 1:
            raise SBMLError(f"{sid} has maxLevel {sp.get(Q + 'maxLevel')}; only Boolean models are supported")
        n = Node(sid)
        if sp.get(Q + "constant") == "true":
            n.kind, n.constant_value = "constant", sp.get(Q + "initialLevel", "0") == "1"
        nodes[sid] = n
    for tr in model.iter(Q + "transition"):
        outs = [o.get(Q + "qualitativeSpecies") for o in tr.iter(Q + "output")]
        if len(outs) != 1:
            raise SBMLError(f"transition {tr.get(Q + 'id')} has {len(outs)} outputs; expected 1")
        n = nodes[outs[0]]
        default = tr.find(f"{Q}listOfFunctionTerms/{Q}defaultTerm")
        dlev = int(default.get(Q + "resultLevel", "0")) if default is not None else 0
        on_parts, off_parts = [], []
        for ft in tr.iter(Q + "functionTerm"):
            cond = _mathml(ft.find(M + "math"))
            (on_parts if int(ft.get(Q + "resultLevel")) == 1 else off_parts).append(cond)
        if not on_parts and not off_parts:
            n.kind, n.constant_value = "constant", dlev == 1
            continue
        if dlev == 0:      # ON exactly when some ON-term holds
            expr = ("or", on_parts) if len(on_parts) != 1 else on_parts[0]
        else:              # default ON: ON unless some OFF-term holds
            expr = ("and", [_negate(c) for c in off_parts]) if len(off_parts) != 1 else _negate(off_parts[0])
        n.expr = expr
        if expr == ("lit", n.id, True):
            n.kind = "input"
        else:
            n.terms = minimize(dnf(expr)) if minimal else dnf(expr)
    # species with no transition keep their value: inputs
    for n in nodes.values():
        if n.expr is None and n.kind == "rule":
            n.kind = "input"
    return BooleanModel(model.get("id") or os.path.basename(path), nodes, path)


def verify(model: BooleanModel, max_inputs: int = 18) -> List[str]:
    """Check every node's extracted rules against its original condition on all input assignments.
    Returns the ids that disagree (none expected); nodes with more inputs than max_inputs are skipped."""
    bad = []
    for n in model.nodes.values():
        if n.kind != "rule":
            continue
        ins = n.inputs
        if len(ins) > max_inputs:
            continue
        ok = True
        for vals in itertools.product((False, True), repeat=len(ins)):
            st = dict(zip(ins, vals))
            fired = any(all(st[a] == v for a, v in t) for t in n.terms)
            if fired != evaluate(n.expr, st):
                ok = False
                break
        n.verified = ok
        if not ok:
            bad.append(n.id)
    return bad


# ---------------------------------------------------------------- readable names

def _short(entity: str) -> str:
    """'Forkhead box protein O3 (AF6q21 protein) (...)' -> 'Forkhead box protein O3'."""
    return re.split(r"\s+\(", entity, maxsplit=1)[0].strip()


def readable_name(nid: str, facets: dict, base: Optional[str]) -> str:
    """A short human name from the graph's entity facet, keeping the author id visible."""
    ent = (facets or {}).get("entity") or ""
    level = re.fullmatch(r".+_(\d)", nid)
    lvl = f" (level {level.group(1)})" if level and base else ""
    if ent.startswith("inherits ") or (not ent and base):
        return f"{base}{lvl}" if base else nid
    if not ent or ent == "None":
        return nid.replace("_", " ")
    kind, _, what = ent.partition(": ")
    if what:
        genes = what.replace(", ", "/")
        label = {"transcript": f"{genes} mRNA", "complex": f"{genes} complex", "family": f"{nid} family ({what})",
                 "representative": f"{nid} ({what})", "merged_cascade": f"{nid} cascade ({what})"}.get(kind, f"{nid} ({what})")
        return label + lvl
    s = _short(ent)
    if (facets or {}).get("role") == "drug":
        return s[0].lower() + s[1:] if s[:1].isupper() and s[1:2].islower() else s
    if s.lower() == nid.lower() or len(s) > 40:          # long UniProt names: the symbol says enough
        return nid + lvl
    return f"{nid} ({s})" + lvl


_SUFFIX = {"pm": "at the plasma membrane", "Ub": "ubiquitinated", "T": "mRNA", "p": "phosphorylated",
           "microenvironment": "from the microenvironment", "nuc": "in the nucleus", "cyt": "in the cytoplasm"}


def apply_names(model: BooleanModel, graph_path: str) -> None:
    """Readable names, synonyms and roles from a qualified graph. A node like PIP3_2 whose
    entity is empty or 'inherits PIP3' is a level copy: 'PIP3 (level 2)'. A node with its own
    entity (HER2_3 = complex ERBB2/ERBB3) keeps its own name even though it ends in _3."""
    with open(graph_path) as f:
        g = json.load(f)
    by_id = {n["id"]: n for n in g.get("nodes", [])}
    memo: Dict[str, str] = {}

    def own_entity(nid: str) -> bool:
        ent = (by_id.get(nid, {}).get("facets", {}) or {}).get("entity") or ""
        return bool(ent) and ent != "None" and not ent.startswith("inherits ")

    def name(nid: str) -> str:
        if nid in memo:
            return memo[nid]
        facets = by_id.get(nid, {}).get("facets", {}) or {}
        lv = re.fullmatch(r"(.+)_(\d)", nid)
        form = re.fullmatch(r"(.+)_([A-Za-z]+)", nid)
        if lv and lv.group(1) in model.nodes and not own_entity(nid):
            out = f"{name(lv.group(1))} (level {lv.group(2)})"
        elif form and form.group(1) in model.nodes and not own_entity(nid):
            out = f"{name(form.group(1))} {_SUFFIX.get(form.group(2), form.group(2))}"
        else:
            out = readable_name(nid, facets, None)
        memo[nid] = out
        return out

    for nid, n in model.nodes.items():
        info = by_id.get(nid, {})
        n.name = name(nid)
        n.synonyms = list(info.get("match_terms", []))
        n.role = (info.get("facets", {}) or {}).get("role", "")


# ---------------------------------------------------------------- writers

def _state(model: BooleanModel, atom: str, on: bool) -> str:
    n = model.nodes.get(atom)
    word = ("present" if on else "absent") if n and n.role == "drug" else ("active" if on else "inactive")
    return f"{model.name(atom)} is {word}"


def english(model: BooleanModel, node: Node) -> str:
    """One node's rules as plain English."""
    head = f"{node.name} [{node.id}]"
    if node.kind == "input":
        return f"{head} is an input: it keeps the value you set."
    if node.kind == "constant":
        return f"{head} is always {'active' if node.constant_value else 'inactive'} in this model."
    if not node.terms:
        return f"{head} can never become active (its condition is always false)."
    alts = []
    for t in node.terms:
        parts = [_state(model, a, v) for a, v in sorted(t, key=lambda x: (not x[1], x[0]))]
        alts.append(", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] if parts else "always")
    if len(alts) == 1:
        return f"{head} becomes active when {alts[0]}."
    return f"{head} becomes active when any of these holds:\n" + "\n".join(f"  {i}. {a}" for i, a in enumerate(alts, 1))


def write_outputs(model: BooleanModel, out_dir: str, stem: Optional[str] = None) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    stem = stem or os.path.splitext(os.path.basename(model.source))[0]
    paths = {k: os.path.join(out_dir, f"{stem}.{k}") for k in ("rules", "md", "json")}
    nodes = list(model.nodes.values())
    with open(paths["rules"], "w") as f:
        f.write(f"# Rules extracted from {os.path.basename(model.source)} by genrule.sbml\n"
                "# Update rules: the body is read in the current state, the head is the node's next state.\n"
                "# A node is ON at the next step if any of its rules fires; otherwise OFF.\n")
        for n in nodes:
            f.write(f"\n# {n.id}: {n.name} ({n.kind})\n")
            if n.kind == "constant" and n.constant_value:
                f.write(f"TRUE -> {n.id}\n")
            for r in n.rules:
                f.write(f"{r}\n")
    with open(paths["md"], "w") as f:
        f.write(f"# Rules of {os.path.basename(model.source)}\n\n")
        f.write("Each node is ON at the next step when one of its conditions holds in the current state.\n\n")
        for role, title in (("drug", "Drugs"), ("model", "Signalling nodes"), ("output", "Outputs"), ("", "Other nodes")):
            group = [n for n in nodes if (n.role or "") == role]
            if group:
                f.write(f"## {title}\n\n")
                for n in group:
                    f.write("- " + english(model, n).replace("\n", "\n  ") + "\n")
                f.write("\n")
    with open(paths["json"], "w") as f:
        json.dump({"model": model.id, "source": os.path.basename(model.source), "nodes": [
            {"id": n.id, "name": n.name, "kind": n.kind, "role": n.role, "synonyms": n.synonyms,
             "constant_value": n.constant_value, "inputs": n.inputs, "verified": n.verified,
             "rules": [str(r) for r in n.rules]} for n in nodes]}, f, indent=1)
    return paths


def summary(model: BooleanModel) -> str:
    nodes = list(model.nodes.values())
    kinds = {k: sum(n.kind == k for n in nodes) for k in ("rule", "input", "constant")}
    rules = model.rules
    sizes = [r.size for r in rules]
    ver = [n for n in nodes if n.verified is not None]
    return (f"{os.path.basename(model.source)}: {len(nodes)} nodes ({kinds['rule']} with rules, {kinds['input']} inputs, "
            f"{kinds['constant']} constants), {len(rules)} rules, conditions per rule {min(sizes, default=0)}-{max(sizes, default=0)} "
            f"(mean {sum(sizes) / max(1, len(sizes)):.1f}); truth-table check: {sum(n.verified for n in ver)}/{len(ver)} nodes agree")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Extract engine rules from SBML-qual Boolean models.")
    ap.add_argument("sbml", nargs="+")
    ap.add_argument("--names", help="qualified graph JSON with readable node names")
    ap.add_argument("--out", default="extracted")
    ap.add_argument("--as-written", action="store_true", help="keep the DNF as written instead of minimizing")
    a = ap.parse_args(argv)
    for p in a.sbml:
        m = read_sbml(p, minimal=not a.as_written)
        if a.names:
            apply_names(m, a.names)
        bad = verify(m)
        paths = write_outputs(m, a.out)
        print(summary(m))
        if bad:
            print("  DISAGREE:", ", ".join(bad))
        print("  wrote", ", ".join(paths.values()))


if __name__ == "__main__":
    main()
