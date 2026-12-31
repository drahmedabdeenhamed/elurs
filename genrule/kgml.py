# SPDX-License-Identifier: MIT
"""Read a KEGG pathway (KGML) and keep only its shape: no names, no ids.

    python3 -m genrule.kgml training/kegg --out training/shapes/kegg.shape.json
    python3 -m genrule.kgml hsa04915.xml hsa04010.xml --out my.shape.json

KGML has no Boolean functions, only signed edges, so this does not produce rules. It measures
what signalling networks look like (fan-in, fan-out, how deep cascades run, how often an edge
inhibits, feedback loops, complexes) so practice tasks can be generated with the same shape.

Edge signs: activation, expression, phosphorylation, indirect effect -> +1;
inhibition, repression, dephosphorylation, ubiquitination -> -1; binding/association is
undirected and only counted. A group (complex) becomes one node whose members must all be on
(AND). Entries listing the same genes are one node. Pathway-map links (type "map") are dropped.
Names are used only to merge duplicate entries and are thrown away; the output holds numbers.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Dict, List, Set, Tuple

POS = {"activation", "expression", "phosphorylation", "indirect effect"}
NEG = {"inhibition", "repression", "dephosphorylation", "ubiquitination"}
NODE_TYPES = {"gene", "compound", "ortholog", "enzyme", "group"}


def read_kgml(path: str) -> Tuple[int, List[Tuple[int, int, int]], int, List[int]]:
    """-> (n_nodes, signed edges (src, dst, sign) on anonymous ints, n_binding, complex sizes)."""
    root = ET.parse(path).getroot()
    entries = {e.get("id"): e for e in root.findall("entry")}
    member_of = {}
    complexes = []
    for e in entries.values():
        if e.get("type") == "group":
            comps = [c.get("id") for c in e.findall("component")]
            complexes.append(len(comps))
            for c in comps:
                member_of[c] = e.get("id")
    key_of: Dict[str, str] = {}
    for eid, e in entries.items():
        if e.get("type") not in NODE_TYPES:
            continue
        key_of[eid] = "group:" + eid if e.get("type") == "group" else e.get("name", eid)
    index: Dict[str, int] = {}
    def node(eid):
        eid = member_of.get(eid, eid)              # an edge to a complex member is an edge to the complex
        k = key_of.get(eid)
        if k is None:
            return None
        return index.setdefault(k, len(index))
    edges: Set[Tuple[int, int, int]] = set()
    binding = 0
    for r in root.findall("relation"):
        a, b = node(r.get("entry1")), node(r.get("entry2"))
        if a is None or b is None or a == b:
            continue
        subs = {s.get("name") for s in r.findall("subtype")}
        if subs & NEG:
            edges.add((a, b, -1))
        elif subs & POS:
            edges.add((a, b, 1))
        elif "binding/association" in subs:
            binding += 1
    used = {x for e in edges for x in e[:2]}
    remap = {old: i for i, old in enumerate(sorted(used))}
    edges_out = sorted((remap[a], remap[b], s) for a, b, s in edges)
    return len(remap), edges_out, binding, complexes


def _sccs(n, adj):
    idx, low, on, st, out, c = {}, {}, set(), [], [], [0]
    def visit(v):
        idx[v] = low[v] = c[0]; c[0] += 1; st.append(v); on.add(v)
        for w in adj[v]:
            if w not in idx:
                visit(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v:
                    break
            out.append(comp)
    for v in range(n):
        if v not in idx:
            visit(v)
    return out


def shape(n: int, edges, binding: int = 0, complexes=()) -> dict:
    """Numbers only: degree distributions, inhibition share, cascade depths, loops, complexes."""
    adj = [[] for _ in range(n)]
    indeg, outdeg = Counter(), Counter()
    for a, b, s in edges:
        adj[a].append(b); indeg[b] += 1; outdeg[a] += 1
    sources = [v for v in range(n) if indeg[v] == 0]
    # cascade depth: longest shortest-path distance from any source to each node
    depth = {}
    for s in sources:
        dist, frontier = {s: 0}, [s]
        while frontier:
            nxt = []
            for v in frontier:
                for w in adj[v]:
                    if w not in dist:
                        dist[w] = dist[v] + 1; nxt.append(w)
            frontier = nxt
        for v, d in dist.items():
            depth[v] = max(depth.get(v, 0), d)
    loops = [c for c in _sccs(n, adj) if len(c) > 1]
    sinks = sum(1 for v in range(n) if outdeg[v] == 0 and indeg[v] > 0)
    neg_in = Counter(b for a, b, s in edges if s < 0)
    return {
        "nodes": n,
        "edges": len(edges),
        "inhibition_share": round(sum(1 for e in edges if e[2] < 0) / max(1, len(edges)), 4),
        "fan_in": dict(sorted(Counter(indeg[v] for v in range(n) if indeg[v]).items())),
        "fan_out": dict(sorted(Counter(outdeg[v] for v in range(n) if outdeg[v]).items())),
        "sources": len(sources),
        "sinks": sinks,
        "depth": dict(sorted(Counter(depth.values()).items())),
        "feedback_loops": len(loops),
        "nodes_in_loops": sum(len(c) for c in loops),
        "complex_sizes": dict(sorted(Counter(complexes).items())),
        "binding_edges": binding,
        "targets_with_inhibitor": sum(1 for v in neg_in),
    }


def merge(shapes: List[dict]) -> dict:
    """Pool several pathways' shapes (counts add, shares are edge-weighted)."""
    out = {"pathways": len(shapes), "nodes": 0, "edges": 0, "sources": 0, "sinks": 0, "feedback_loops": 0,
           "nodes_in_loops": 0, "binding_edges": 0, "targets_with_inhibitor": 0}
    inh = 0.0
    for key in ("fan_in", "fan_out", "depth", "complex_sizes"):
        c = Counter()
        for s in shapes:
            c.update({int(k): v for k, v in s[key].items()})
        out[key] = dict(sorted(c.items()))
    for s in shapes:
        for k in ("nodes", "edges", "sources", "sinks", "feedback_loops", "nodes_in_loops", "binding_edges",
                  "targets_with_inhibitor"):
            out[k] += s[k]
        inh += s["inhibition_share"] * s["edges"]
    out["inhibition_share"] = round(inh / max(1, out["edges"]), 4)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Strip KGML pathways to their shape (numbers only).")
    ap.add_argument("kgml", nargs="+", help="KGML files, or folders of them (every .xml / .kgml inside)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import glob, os
    files = []
    for p in a.kgml:
        files += sorted(glob.glob(os.path.join(p, "*.xml")) + glob.glob(os.path.join(p, "*.kgml"))) if os.path.isdir(p) else [p]
    shapes = []
    for p in files:
        s = shape(*read_kgml(p))
        print(f"{os.path.basename(p)}: {s['nodes']} nodes, {s['edges']} signed edges, "
              f"{s['inhibition_share']:.0%} inhibition, {s['feedback_loops']} feedback loops")
        shapes.append(s)
    res = merge(shapes)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"pooled {len(shapes)} pathways -> {a.out}")


if __name__ == "__main__":
    main()
