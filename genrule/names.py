# SPDX-License-Identifier: MIT
"""Gene names as papers write them -> official symbols, for the web page's literature reader.

    python3 -m genrule.names build training/lexicon/hgnc_complete_set.txt     # writes genrule/lexicon/names.json

genrule.lexicon matches symbols with their exact case. Papers also write them in lower case (atm, c-jun),
hyphenated (IGF-1R, ck-2), as earlier symbols, or as full names (glycogen synthase kinase 3 beta). Here a
name is reduced to its letters and digits, and `rewrite` puts the official symbol in its place.
Kept from HGNC (CC0): approved, previous and alias symbols, and approved, previous and alias names, of
protein-coding genes. A form that several genes share goes to the gene it is the approved symbol of, else
the only gene it is a previous symbol of, else it is dropped. Symbols that are English words are dropped.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional, Set

PATH = os.path.join(os.path.dirname(__file__), "lexicon", "names.json")
_GREEK = "alpha|beta|gamma|delta|epsilon|zeta|eta|theta|kappa|lambda|sigma"
# laboratory words and amino-acid positions that are also somebody's alias
_LAB = set("""atp adp gtp gdp gmp amp camp cgmp dna rna mrna cdna sirna shrna pcr gst flag his myctag gfp egfp cho hek hela cos nih
ser thr tyr lys arg cys asp glu gly ala val leu ile pro phe trp met asn gln kda lps pma tpa egta edta sds page elisa chip mab igg
sh2 sh3 wt ko kd er golgi mice mouse rat human cell cells kinase kinases protein proteins receptor receptors factor complex domain
map mapk erk jnk akt pka pkc pkb ras raf mek box ring hect nls nes utr orf itam itim cns pns wb ip ems aml cml cll hcc gbm nsclc ros
mef2 arrestin fig figs table type class group family member subunit isoform vitro vivo via per ii iii iv""".split())
# names made only of these words say what kind of protein it is, not which one
_KIND = set("""transcription growth factor protein kinase phosphatase receptor ligase ubiquitin e3 e2 e1 e3ubiquitin tyrosine serine
threonine specific dual nuclear binding interacting associated membrane cell surface zinc finger homeobox domain containing family
member like type and of the subunit regulatory catalytic heat shock cytoskeletal arrestin adaptor adapter scaffold tumor tumour suppressor""".split())
_SITE = re.compile(r"(?:[a-z]|ser|thr|tyr|lys|arg|cys)\d+[a-z]?|p\d+|\d+\w?|type\w+")
_WORD = re.compile(r"[A-Za-z0-9]+")


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def build(tsv: str, out: str = PATH, words: str = "/usr/share/dict/words") -> dict:
    with open(words, encoding="utf-8") as f:
        english = {w.strip().lower() for w in f}
    levels: List[Dict[str, Set[str]]] = [{}, {}, {}]                # approved, previous, alias symbols
    names: List[Dict[str, Set[str]]] = [{}, {}, {}]
    words_too: Dict[str, str] = {}
    with open(tsv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["status"] != "Approved" or r["locus_group"] != "protein-coding gene":
                continue
            s = r["symbol"]
            for d, col in zip(levels, ("symbol", "prev_symbol", "alias_symbol")):
                for x in r[col].split("|"):
                    k = key(x)
                    if col == "symbol" and len(k) >= 3 and k.isalpha() and k not in _LAB and _english(k, english) \
                            and k not in ("son", "set", "rest", "impact", "large", "cat", "was", "fat", "mice"):
                        words_too[k] = s                  # BAD, SKI, TEC: read only when written 'Bad'
                    if len(k) >= 3 and " " not in x and not _SITE.fullmatch(k) and k not in _LAB \
                            and not (k.isalpha() and _english(k, english)) \
                            and not (k.isalpha() and len(k) == 3 and col != "symbol"):     # 'aat', 'cis'
                        d.setdefault(k, set()).add(s)
            for d, col in zip(names, ("name", "prev_name", "alias_name")):
                for x in r[col].split("|"):
                    x = re.sub(r"\s*\(.*?\)", "", x)
                    k = key(x)
                    parts = re.findall(r"[a-z0-9]+", x.lower())
                    if len(x) <= 70 and not set(parts) <= _KIND and (
                            len(parts) >= 2 and len(k) >= 9
                            or len(parts) == 1 and len(k) >= 8 and k.isalpha() and k not in english):     # 'calcyclin'
                        d.setdefault(k, set()).add(s)

    def settle(dicts):
        one: Dict[str, str] = {}
        for d in dicts:                                   # an earlier level wins; a shared form is dropped
            for k, v in d.items():
                if k not in one:
                    one[k] = next(iter(v)) if len(v) == 1 else ""
        return {k: v for k, v in sorted(one.items()) if v}
    lex = {"source": os.path.basename(tsv), "symbols": settle(levels), "names": settle(names), "words": words_too}
    with open(out, "w") as f:
        json.dump(lex, f, separators=(",", ":"))
    return lex


def _english(k: str, words: Set[str]) -> bool:
    return any(w in words for w in (k, k.rstrip("s"), re.sub(r"(?:ed|ing|es)$", "", k), re.sub(r"(?:ed|ing)$", "e", k)))


# Common protein names that HGNC gives to several genes, to another gene, or not at all, and symbols that
# are English words. Any case; Greek letters spelled out. A family name goes to the family the lexicon
# knows (genrule.lexicon.FAMILIES), or else to its best-known member. Written from general knowledge.
COMMON = {x.strip(): gene for gene, xs in {
    # families
    "AKT": "akt, pkb", "JNK": "jnk, jnks, sapk", "PKC": "pkc", "AMPK": "ampk", "S6K": "s6k, p70s6k", "MEK": "mek, mek1/2",
    "ERK": "erk, erk1/2, mapk, mapks, p42/p44, p42/44, p44/42, p42/p44 mapk, p42/44 mapk, p44/42 mapk, map kinase, map kinases, "
           "mitogen-activated protein kinase, mitogen-activated protein kinases",
    "PKA": "pka, camp-dependent protein kinase, cyclic amp-dependent protein kinase", "PI3K": "pi3k, pi3-k, pi(3)k, pi-3k",
    "NF-kB": "nf-kappab, nfkappab, nf-kb, nfkb", "p38": "p38, p38mapk, p38 mapk, p38 map kinase",
    # cytokines, growth factors, receptors
    "TGFB1": "tgf-beta, tgfbeta, tgf-beta1, tgfbeta1, tgfb", "TNF": "tnf-alpha, tnfalpha", "IFNG": "ifn-gamma, ifngamma, interferon-gamma",
    "IFNA1": "ifn-alpha, ifnalpha", "IL1B": "il-1beta, il1beta", "KDR": "vegfr-2, vegfr2", "SHH": "sonic hedgehog",
    "NOTCH1": "notch", "PTCH1": "ptc, ptc1, ptc-1, patched", "SMO": "smo, smoothened", "NTRK1": "trka", "NTRK2": "trkb", "MET": "c-met", "KIT": "c-kit",
    "NR3C1": "glucocorticoid receptor", "ESR1": "eralpha", "ESR2": "erbeta",
    # kinases and phosphatases
    "SRC": "c-src, src", "ABL1": "c-abl, abl", "LCK": "p56lck", "CSK": "p50csk", "FYN": "p59fyn", "PTK2": "fak", "PTK2B": "pyk2",
    "GSK3B": "gsk-3beta, gsk3beta, gsk-3, gsk3", "BRAF": "b-raf", "RAF1": "c-raf, raf-1", "MAPK1": "erk2, p42 mapk, p42mapk", "MAPK3": "erk1, p44 mapk, p44mapk",
    "IKBKB": "ikkbeta, ikk-beta, ikk2", "CHUK": "ikkalpha, ikk-alpha, ikk1", "MAP3K7": "tak1", "MAP3K5": "ask1", "PAK1": "pak", "SGK1": "sgk",
    "PRKCA": "pkcalpha, pkc-alpha, pkc alpha", "PRKCB": "pkcbeta, pkc-beta, pkc beta", "PRKCD": "pkcdelta, pkc-delta, pkc delta",
    "PRKCE": "pkcepsilon, pkc-epsilon, pkc epsilon", "PRKCZ": "pkczeta, pkc-zeta, pkc zeta", "PRKCQ": "pkctheta, pkc-theta, pkc theta",
    "PRKD1": "pkd", "PRKG1": "pkg", "CSNK2A1": "ck2, ckii, casein kinase 2, casein kinase ii", "CSNK1A1": "ck1, ck1alpha", "CSNK1D": "ck1delta",
    "CSNK1E": "ck1epsilon, cki epsilon, cki-epsilon", "CAMK2A": "camkii, camk2", "AURKA": "aurora-a, aurora a, aurora kinase a",
    "AURKB": "aurora-b, aurora b, aurora kinase b", "CDK1": "cdc2", "LATS1": "lats", "PPP1CA": "pp1", "PPP2CA": "pp2a", "PTPN6": "shp-1, shp1",
    "PTPN11": "shp-2, shp2", "PTPN12": "ptp-pest", "DUSP1": "mkp-1, mkp1", "DUSP3": "vhr",
    # transcription factors and their partners
    "NFE2L2": "nrf2, nrf-2", "HIF1A": "hif-1, hif-1alpha, hif1alpha, hif1", "FOS": "c-fos", "JUN": "c-jun", "MYB": "c-myb", "MYBL2": "b-myb", "MAF": "c-maf",
    "CREB1": "creb", "CREBBP": "cbp", "EP300": "p300", "RELA": "p65", "NFKB1": "p50, p105", "NFKBIA": "ikappabalpha, ikbalpha, ikappab-alpha",
    "FOXO1": "fkhr, fkhr1", "FOXO3": "fkhrl1, fkhrl-1", "FOXO4": "afx", "SNAI1": "snail", "SNAI2": "slug", "YAP1": "yap", "WWTR1": "taz", "GLI1": "gli",
    # apoptosis, cell cycle, adaptors, others
    "BCL2L11": "bim", "BAX": "bax", "BAK1": "bak", "BBC3": "puma", "PMAIP1": "noxa", "CASP3": "caspase-3", "CASP8": "caspase-8", "CASP9": "caspase-9",
    "CYCS": "cytochrome c", "CCNA2": "cyclin a", "CDKN1C": "p57", "CDKN2B": "p15", "CDKN2D": "p19arf", "CBL": "c-cbl, cbl", "NCK1": "nck",
    "SHC1": "p52shc, p66shc, shc", "HSPA1A": "hsp70", "HSP90AA1": "hsp90", "AXIN1": "axin", "DVL1": "dvl, dishevelled", "NUMB": "numb", "MAPT": "tau",
    "CDKN1A": "p21", "CDKN1B": "p27", "NRF1": "nrf-1", "EIF2AK2": "pkr", "RPS6KA1": "rsk", "PRKG2": "cgkii, cyclic gmp-dependent protein kinase ii, cgmp-dependent protein kinase ii",
    "EEF2K": "eef2 kinase", "OPRM1": "mu-opioid receptor, mu opioid receptor", "CTNND2": "delta-catenin", "CTNNB1": "beta-catenin",
    "RHEB": "rheb", "PRKN": "parkin", "TERT": "htert",
}.items() for x in xs.split(",")}

_LEX: Optional[dict] = None


def load() -> dict:
    global _LEX
    if _LEX is None:
        with open(PATH) as f:
            _LEX = json.load(f)
    return _LEX


def rewrite(text: str, taken) -> str:
    """Put official symbols in place of the names found in `text`. `taken` holds (start, end) spans the
    lexicon already reads; a longer name may replace one, an equal or shorter one may not."""
    lex = load()
    toks = [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(text)]
    out, last, i = [], 0, 0
    while i < len(toks):
        hit = None
        for n in range(min(9, len(toks) - i), 0, -1):
            a, b = toks[i][0], toks[i + n - 1][1]
            raw, k = text[a:b], key(text[a:b])
            if n > 1 and re.search(r"[^\w\s,/'-]|\s{2,}|\n", raw):
                continue
            sym = lex["names"].get(k) if n > 1 or len(k) >= 8 else None
            if not sym and (n == 1 or re.fullmatch(rf"(?:[A-Za-z0-9]+-){{{n - 1}}}[A-Za-z0-9]+", raw)
                            or n == 2 and re.fullmatch(rf"[A-Za-z]{{2,}}\d* (?:\d[A-Za-z]?|{_GREEK})", raw)):
                sym = lex["symbols"].get(k)
                g = re.fullmatch(rf"(.*?)({_GREEK})", k) if not sym else None      # gsk3beta -> gsk3b
                if g and len(g.group(1)) >= 3:
                    sym = lex["symbols"].get(g.group(1) + g.group(2)[0])
                if not sym and n == 1 and re.fullmatch(r"h[A-Z]\w{2,}", raw):       # hCenexin1, hNumb
                    sym = lex["symbols"].get(k[1:])
                if not sym and n == 1 and re.fullmatch(r"[A-Z][a-z]+", raw) and re.search(r"[a-z,] $", text[:a]):
                    sym = lex["words"].get(k)                                        # 'phosphorylation of Bad'
            if sym and not any(x < b and a < y and (y - x) >= (b - a) for x, y in taken):
                hit = (a, b, n, sym)
                break
        if hit:
            out += [text[last:hit[0]], hit[3]]
            last, i = hit[1], i + hit[2]
        else:
            i += 1
    return "".join(out) + text[last:]


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "build":
        sys.exit(__doc__)
    d = build(sys.argv[2])
    print(f"{len(d['symbols'])} symbols, {len(d['names'])} names -> {PATH}")
