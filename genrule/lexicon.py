# SPDX-License-Identifier: MIT
"""Gene and protein names for reading the literature without a model: HGNC plus common families.

    python3 -m genrule.lexicon build hgnc_complete_set.txt     # writes genrule/lexicon/hgnc.json
    python3 -m genrule.lexicon find "Loss of PTEN results in constitutive activation of AKT."

Source: the HGNC complete set (genenames.org, CC0). Kept: protein-coding genes and microRNAs,
with approved symbol, approved name, alias symbols and previous symbols. Matching rules, to keep
ordinary words from turning into genes:
  - symbols and aliases match with their exact case, except that a symbol with a digit
    (AKT1, CDK4, S6K1) also matches in any case (Akt1, s6k1);
  - aliases shorter than 3 characters, or shared by several genes, are dropped unless they are
    some gene's approved symbol;
  - approved names of two words or more ('cyclin D1') match in any case.
FAMILIES holds the family and complex names papers use (PI3K, ERK, mTORC1, CDK4/6); its members
follow the HGNC gene groups. A family mention is reported as the family, not as one gene.
"""
from __future__ import annotations

import csv
import json
import os
import re
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(__file__)
DEFAULT_LEXICON = os.path.join(HERE, "lexicon", "hgnc.json")

# family / complex -> (names used in papers, member HGNC symbols)
FAMILIES: Dict[str, Tuple[List[str], List[str]]] = {
    "PI3K": (["PI3K", "PI3Ks", "PI3-kinase", "PI 3-kinase", "phosphoinositide 3-kinase", "phosphatidylinositol 3-kinase",
              "PI3Kalpha", "PI3K-alpha"], ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1"]),
    "AKT": (["AKT", "Akt", "PKB", "protein kinase B"], ["AKT1", "AKT2", "AKT3"]),
    "ERK": (["ERK", "Erk", "ERK1/2", "Erk1/2", "ERKs", "p44/42 MAPK"], ["MAPK3", "MAPK1"]),
    "MEK": (["MEK", "Mek", "MEK1/2", "MAPK kinase"], ["MAP2K1", "MAP2K2"]),
    "RAF": (["RAF", "Raf", "RAF kinases"], ["ARAF", "BRAF", "RAF1"]),
    "RAS": (["RAS", "Ras"], ["HRAS", "KRAS", "NRAS"]),
    "MTOR": (["mTOR", "MTOR"], ["MTOR"]),
    "mTORC1": (["mTORC1", "mTOR complex 1", "TORC1"], ["MTOR", "RPTOR", "MLST8"]),
    "mTORC2": (["mTORC2", "mTOR complex 2", "TORC2"], ["MTOR", "RICTOR", "MLST8", "MAPKAP1"]),
    "CDK4/6": (["CDK4/6", "CDK4/CDK6", "Cdk4/6", "CDK4 and CDK6"], ["CDK4", "CDK6"]),
    "cyclin D": (["cyclin D", "D-type cyclins", "D-type cyclin"], ["CCND1", "CCND2", "CCND3"]),
    "cyclin E": (["cyclin E"], ["CCNE1", "CCNE2"]),
    "S6K": (["S6K", "p70S6K", "p70 S6 kinase", "S6 kinase"], ["RPS6KB1", "RPS6KB2"]),
    "ER": (["estrogen receptor", "oestrogen receptor", "ER", "ERalpha", "ER-alpha", "estrogen receptor alpha"], ["ESR1"]),
    "PR": (["progesterone receptor", "PR"], ["PGR"]),
    "HER2": (["HER2", "HER-2", "ErbB2", "HER2/neu"], ["ERBB2"]),
    "EGFR": (["EGFR", "EGF receptor", "ErbB1", "HER1"], ["EGFR"]),
    "JNK": (["JNK", "JNKs", "c-Jun N-terminal kinase"], ["MAPK8", "MAPK9", "MAPK10"]),
    "p38": (["p38", "p38 MAPK"], ["MAPK14", "MAPK11", "MAPK12", "MAPK13"]),
    "NF-kB": (["NF-kB", "NF-kappaB", "NFkB", "NF-kappa B"], ["NFKB1", "RELA"]),
    "AMPK": (["AMPK", "AMP-activated protein kinase"], ["PRKAA1", "PRKAA2"]),
    "PKA": (["PKA", "protein kinase A"], ["PRKACA", "PRKACB"]),
    "PKC": (["PKC", "protein kinase C"], ["PRKCA", "PRKCB", "PRKCD"]),
    "TSC": (["TSC", "TSC1/2", "TSC1/TSC2", "tuberous sclerosis complex"], ["TSC1", "TSC2"]),
    "RB": (["Rb", "pRb", "RB", "retinoblastoma protein"], ["RB1"]),
    "E2F": (["E2F", "E2Fs"], ["E2F1", "E2F2", "E2F3"]),
    "STAT3": (["STAT3", "Stat3"], ["STAT3"]),
    "BCL-2": (["Bcl-2", "BCL-2", "Bcl2"], ["BCL2"]),
    "MYC": (["c-Myc", "c-MYC", "Myc", "MYC"], ["MYC"]),
    "FOXO": (["FOXO", "FoxO", "FOXOs"], ["FOXO1", "FOXO3", "FOXO4"]),
    # protein names that papers use for one gene and HGNC lists ambiguously or not at all
    "p21": (["p21", "p21Cip1", "p21WAF1", "p21Waf1/Cip1"], ["CDKN1A"]),
    "p27": (["p27", "p27Kip1"], ["CDKN1B"]),
    "p16": (["p16", "p16INK4a"], ["CDKN2A"]),
    "E-cadherin": (["E-cadherin"], ["CDH1"]),
    "N-cadherin": (["N-cadherin"], ["CDH2"]),
    "Bcl-xL": (["Bcl-xL", "BCL-XL", "Bcl-XL"], ["BCL2L1"]),
}


def build(tsv_path: str, out_path: str = DEFAULT_LEXICON) -> dict:
    exact: Dict[str, List[str]] = {}       # exact-case surface -> symbols
    names: Dict[str, str] = {}             # lower-case approved name -> symbol
    alias_count: Dict[str, int] = {}
    rows = []
    with open(tsv_path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["status"] != "Approved":
                continue
            if r["locus_group"] != "protein-coding gene" and r["locus_type"] != "RNA, micro":
                continue
            rows.append(r)
            for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
                if a:
                    alias_count[a] = alias_count.get(a, 0) + 1
    symbols = {r["symbol"] for r in rows}
    for r in rows:
        s = r["symbol"]
        exact.setdefault(s, []).append(s)
        for a in (r["alias_symbol"] + "|" + r["prev_symbol"]).split("|"):
            if not a or a in symbols:
                continue
            if len(a) < 3 or alias_count[a] > 1 or " " in a:
                continue
            exact.setdefault(a, []).append(s)
        nm = r["name"].strip()
        if len(nm.split()) >= 2 and len(nm) <= 60:
            names.setdefault(nm.lower(), s)
    lex = {"source": os.path.basename(tsv_path), "genes": len(rows),
           "exact": {k: sorted(set(v)) for k, v in exact.items()}, "names": names}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(lex, f, separators=(",", ":"))
    return lex


_LEX: Optional[dict] = None


def load(path: str = DEFAULT_LEXICON) -> dict:
    global _LEX
    if _LEX is None or path != DEFAULT_LEXICON:
        if not os.path.exists(path):
            raise FileNotFoundError(f"No gene lexicon at {path}. Build it: python3 -m genrule.lexicon build hgnc_complete_set.txt")
        with open(path) as f:
            lex = json.load(f)
        lex["fold"] = {}
        greek = {"A": "alpha", "B": "beta", "G": "gamma", "D": "delta", "E": "epsilon"}
        for k, v in lex["exact"].items():
            if re.search(r"\d", k) and len(k) >= 3:
                lex["fold"].setdefault(k.lower(), sorted(set(v)))
                m = re.fullmatch(r"([A-Z0-9]*\d)([ABGDE])", k)
                if m and k in v:                     # GSK3B -> GSK3beta, PIK3CA stays as is
                    for sep in ("", "-"):
                        lex["fold"].setdefault((m.group(1) + sep + greek[m.group(2)]).lower(), [k])
        if path != DEFAULT_LEXICON:
            return lex
        _LEX = lex
    return _LEX


_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9](?![A-Za-z0-9])|(?<![A-Za-z0-9])[A-Za-z0-9](?![A-Za-z0-9])")


def find(sentence: str, lex: Optional[dict] = None) -> List[Tuple[str, int, int, str]]:
    """Gene and family mentions as (id, start, end, surface), longest match first, no overlaps.
    id is a family name from FAMILIES or an HGNC symbol."""
    from .literature import normalize
    lex = lex or load()
    s = normalize(sentence)
    cand: List[Tuple[int, int, str]] = []
    for fam, (fnames, _) in FAMILIES.items():
        for nm in fnames:
            flags = 0 if (len(nm) <= 3 or nm.isupper()) else re.I
            for m in re.finditer(r"(?<![A-Za-z0-9])(?:p-)?" + re.escape(nm) + r"(?:s)?(?![A-Za-z0-9/])", s, flags):
                mem = FAMILIES[fam][1]
                cand.append((m.start(), m.end(), mem[0] if len(mem) == 1 else fam))
    for m in _TOKEN.finditer(s):
        tok = m.group(0)
        core = tok[2:] if tok.startswith("p-") else tok
        hits = lex["exact"].get(core) or lex["fold"].get(core.lower())
        if hits and len(hits) == 1:
            cand.append((m.start(), m.end(), hits[0]))
    low = s.lower()
    for nm, sym in lex["names"].items():
        i = low.find(nm)
        while i >= 0:
            j = i + len(nm)
            if (i == 0 or not low[i - 1].isalnum()) and (j == len(low) or not low[j].isalnum()):
                cand.append((i, j, sym))
            i = low.find(nm, j)
    cand.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    out: List[Tuple[str, int, int, str]] = []
    for a, b, idd in cand:
        if any(a < y and x < b for _, x, y, _ in out):
            continue
        out.append((idd, a, b, s[a:b]))
    return sorted(out, key=lambda t: t[1])


def nodes_for(passage: str, lex: Optional[dict] = None):
    """Nodes (literature.Node) for every gene or family named in the passage."""
    from .literature import Node, split_sentences
    found: Dict[str, List[str]] = {}
    for sent in split_sentences(passage):
        for idd, _, _, surf in find(sent, lex):
            names = found.setdefault(idd, [])
            core = surf[2:] if surf.startswith("p-") else surf
            if core not in names:
                names.append(core)
    return [Node(i, n) for i, n in found.items()]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Build or query the gene-name lexicon.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("tsv"); b.add_argument("--out", default=DEFAULT_LEXICON)
    q = sub.add_parser("find"); q.add_argument("text")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        lex = build(a.tsv, a.out)
        print(f"{lex['genes']} genes, {len(lex['exact'])} symbols and aliases, {len(lex['names'])} names -> {a.out}")
    else:
        for idd, s, e, surf in find(a.text):
            print(f"{surf!r} -> {idd}")


if __name__ == "__main__":
    main()
