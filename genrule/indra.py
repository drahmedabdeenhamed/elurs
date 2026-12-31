# SPDX-License-Identifier: MIT
"""INDRA as an answer key for arrows: does INDRA hold a statement A -> B, and with which sign?

Uses the public INDRA CoGEx service (POST /api/get_statements); only node names are sent. INDRA is
never a source of regulators in the same run. Evidence from the paper the sentence came from is left
out, because INDRA is partly built by text mining and may have read the same sentence. A failed
request is an error, never "not found". Answers are cached.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from collections import Counter
from typing import Dict, List, Optional, Sequence

from .lexicon import FAMILIES, load
from .literature import base_id

URL = "https://discovery.indra.bio/api/get_statements"
POSITIVE, NEGATIVE = {"Activation", "IncreaseAmount"}, {"Inhibition", "DecreaseAmount"}
UNDIRECTED = {"Complex", "Association", "Influence"}
MAX_NAMES = 4
MAJORITY = 2 / 3            # share of the signed evidence needed to call a sign


# nodes whose short name means something else to a gene lookup, or that are not genes
FIXED = {"PDK1": ["PDPK1"], "E2": ["estradiol", "17beta-estradiol"], "NO": ["nitric oxide"], "DAG": ["diacylglycerol"],
         "Ca2": ["calcium(2+)"], "IP3": ["1D-myo-inositol 1,4,5-trisphosphate"], "CREB": ["CREB1"], "CALM": ["CALM1"],
         "MAPK": ["ERK", "MAPK1", "MAPK3", "ARAF"], "cycE_CDK2": ["CCNE1", "CDK2"], "CDK46": ["CDK4", "CDK6"],
         "p21_p27": ["CDKN1A", "CDKN1B"], "HER2_3": ["ERBB2", "ERBB3"], "cycD_CDK46": ["CCND1", "CDK4", "CDK6"],
         "cycD_CDK4/6": ["CCND1", "CDK4", "CDK6"], "KRT": ["KRT40"]}


def names_for(node: str, means: str) -> List[str]:
    """Names to ask INDRA for: the family (PI3K, AKT, ERK ...) and its genes, else the gene symbol."""
    base = re.sub(r"_(T|pm)$", "", base_id(node))
    if base in FIXED:
        return FIXED[base]
    parts = [re.sub(r" (mRNA|transcript|gene expression)$", "", p.strip()) for p in means.split(",")]
    for key, (aliases, genes) in FAMILIES.items():
        if any(x.lower() == base.lower() for x in [key] + aliases):
            return ([key] + [g for g in genes if g != key])[:MAX_NAMES]
    exact = load()["exact"]
    genes = [exact[p][0] for p in [base] + parts if len(exact.get(p, [])) == 1]
    out = genes[:1] or [p for p in [base] + parts[:2] if p][:2]
    return list(dict.fromkeys(out))[:MAX_NAMES]


class Indra:
    def __init__(self, cache: str) -> None:
        self.path, self.lock = cache, threading.Lock()
        self.c: Dict[str, dict] = {}
        if os.path.exists(cache):
            with open(cache) as f:
                self.c = json.load(f)

    def ask(self, a: str, b: str) -> dict:
        """{'stmts': [{'type', 'pmids': [one per evidence]}]} or {'error': ...}"""
        k = f"{a}|{b}"
        if k in self.c and "error" not in self.c[k]:
            return self.c[k]
        body = json.dumps({"agent": a, "agent_role": "subject", "other_agent": b, "other_role": "object",
                           "limit": 200, "evidence_limit": 100}).encode()
        r = {"error": "no answer"}
        for attempt in range(3):
            try:
                req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    r = {"stmts": [{"type": s["type"], "pmids": [str(e.get("pmid") or "") for e in s.get("evidence", [])]}
                                   for s in json.loads(resp.read())]}
                break
            except Exception as e:  # noqa: BLE001
                r = {"error": str(e)[:200]}
                time.sleep(2 * (attempt + 1))
        with self.lock:
            self.c[k] = r
        return r

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with self.lock, open(self.path, "w") as f:
            json.dump(self.c, f)


def verdict(answers: Sequence[dict], skip_pmid: str = "") -> dict:
    """INDRA's call for A -> B over all name pairs."""
    n: Counter = Counter()
    for ans in answers:
        for s in ans.get("stmts", []):
            if s["type"] in UNDIRECTED:
                continue
            k = "pos" if s["type"] in POSITIVE else "neg" if s["type"] in NEGATIVE else "unsigned"
            n[k] += sum(p != skip_pmid or not p for p in s["pmids"])
    signed = n["pos"] + n["neg"]
    sign: Optional[bool] = None
    if signed and max(n["pos"], n["neg"]) / signed >= MAJORITY:
        sign = n["pos"] > n["neg"]
    found = signed + n["unsigned"] > 0
    err = any("error" in a for a in answers)
    state = "error" if err and not found else "found" if found else "not found"
    return {"state": state, "sign": sign, **{k: n[k] for k in ("pos", "neg", "unsigned")}}


def grade(sign: Optional[bool], v: dict) -> str:
    """One translator arrow against INDRA's call."""
    if v["state"] != "found":
        return v["state"]
    if sign is None or v["sign"] is None:
        return "found, sign not comparable"
    return "supported" if sign == v["sign"] else "opposite sign"
