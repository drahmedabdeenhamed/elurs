# SPDX-License-Identifier: MIT
"""SIGNOR, the hand-curated gold standard for signed arrows (TRAINING_DATA.md, section 21).

Reads a saved SIGNOR table (TSV with header). Each row is one vote for a pair: "up-regulates ..." is
activation, "down-regulates ..." is inhibition; rows without a sign are ignored.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

# benchmark name -> further SIGNOR entity names for the same thing
ENTITIES = {
    "ERK": ["ERK1/2"], "MEK": ["MEK1/2"], "diacylglycerol": ["1,2-diacyl-sn-glycerol"], "RAS": ["RAS"],
    "TSC": ["TSC1/2", "TSC1/TSC2", "TSC"], "PI3K": ["PI3K"], "S6K": ["P70S6K", "p70S6K"],
}
COMPLEXES = {"CCND1": ["CyclinD1/CDK4", "CyclinD1/CDK6", "CyclinD/CDK4", "CyclinD/CDK6"], "CCNE1": ["CyclinE/CDK2", "CyclinE1/CDK2"]}


class Signor:
    def __init__(self, path: str) -> None:
        csv.field_size_limit(10**8)
        self.votes: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        with open(path, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                e = r["EFFECT"]
                s = True if e.startswith("up-regulates") else False if e.startswith("down-regulates") else None
                if s is not None:
                    self.votes[(r["ENTITYA"].lower(), r["ENTITYB"].lower())][s] += 1

    def verdict(self, a_names: Sequence[str], b_names: Sequence[str]) -> dict:
        def expand(names: Sequence[str], complexes: bool) -> List[str]:
            out = list(names)
            for n in names:
                out += ENTITIES.get(n, []) + (COMPLEXES.get(n, []) if complexes else [])
            return sorted({x.lower() for x in out})
        # a cyclin's complexes count only for nodes that stand for the cyclin together with its CDK
        cx = lambda ns: any(n in COMPLEXES for n in ns) and any(n.startswith("CDK") for n in ns)
        n: Counter = Counter()
        for a in expand(a_names, cx(a_names)):
            for b in expand(b_names, cx(b_names)):
                n += self.votes.get((a, b), Counter())
        sign: Optional[bool] = None
        if n and len(n) == 1:
            sign = next(iter(n))
        return {"state": "found" if n else "not found", "sign": sign, "pos": n[True], "neg": n[False]}
