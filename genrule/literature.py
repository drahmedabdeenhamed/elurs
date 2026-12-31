# SPDX-License-Identifier: MIT
"""Recognize interactions between model nodes in literature sentences. Deterministic; no language model.

Given a passage and two nodes A and B (each with its names), `judge` answers:
    Q1  does the passage state that A affects B?          yes / no
    Q2  according to it, A ... B?                         increases / decreases / not stated
and names the evidence (the sentence and the trigger word). `extract` finds every pair of
known nodes that a passage links, and `check` compares a found link with the model's rules.

How it reads (per sentence, both nodes mentioned):
  1. Mentions: each node's names, plus spelling variants (Greek letters, hyphens, HER-2 /
     HER2 / ErbB2, plurals, 'p-AKT'), plus a small alias table for common signalling names.
  2. A trigger word links them in the A -> B direction:
        A activates / phosphorylates / induces / suppresses ... B         (active)
        B is activated / phosphorylated ... by A                            (passive)
        activation / phosphorylation ... of B by A                          (nominal)
        A-mediated / -induced / -dependent <trigger> of B                   (modifier)
        B ... downstream of A ;  A ... upstream of B ;  the A/B axis, A-B signalling
     The same patterns with A and B swapped give the reverse direction (B affects A).
  3. Plain lists ('EGFR, HER2, and HER3') and negated triggers ('does not activate') do not count.
  4. Q2 is about amount: expression / production / levels up (upregulates, induces, produces,
     increases ...) or down (suppresses, represses, downregulates, degrades ...). Activity words
     (activates, phosphorylates, binds, inhibits) give the effect but leave Q2 'not stated',
     which is how the human labels in training/labels read them.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------- names

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa", "ε": "epsilon", "μ": "mu"}

# common signalling aliases (lower-case key: extra names). Extends whatever names the data gives.
ALIASES: Dict[str, List[str]] = {
    "her2": ["ERBB2", "HER-2", "ErbB2", "ErbB-2", "neu", "HER2/neu"],
    "erbb2": ["HER2", "HER-2", "ErbB2"],
    "her3": ["ERBB3", "HER-3", "ErbB3"],
    "erbb3": ["HER3", "HER-3", "ErbB3"],
    "egfr": ["ERBB1", "HER1", "EGF receptor", "ErbB1"],
    "erbb1": ["EGFR", "HER1", "ErbB1"],
    "esr1": ["ERalpha", "ER alpha", "estrogen receptor alpha", "oestrogen receptor", "estrogen receptor", "ER"],
    "eralpha": ["ESR1", "ER alpha", "estrogen receptor alpha", "estrogen receptor", "ER"],
    "er": ["estrogen receptor", "ERalpha", "ESR1"],
    "mapk": ["ERK", "ERK1/2", "MAPK1", "MAPK3", "ERK1", "ERK2", "RAF", "MEK"],
    "mek1": ["MEK", "MEK1/2", "MAP2K1", "MEK1"],
    "raf1": ["CRAF", "c-Raf", "Raf-1", "RAF"],
    "ras": ["HRAS", "KRAS", "NRAS", "Ras"],
    "pi3k": ["PIK3CA", "p110alpha", "PI3Kalpha", "phosphoinositide 3-kinase", "phosphatidylinositol 3-kinase"],
    "akt": ["PKB", "protein kinase B", "AKT1", "AKT2", "AKT3"],
    "akt1": ["AKT", "Akt", "PKB", "protein kinase B"],
    "mtorc1": ["mTOR complex 1", "mTOR"],
    "mtorc2": ["mTOR complex 2"],
    "tsc": ["TSC1", "TSC2", "tuberous sclerosis complex", "TSC1/2"],
    "pdk1": ["PDPK1", "PDK-1"],
    "pras40": ["AKT1S1"],
    "s6k": ["S6K1", "RPS6KB1", "p70S6K", "S6 kinase"],
    "eif4f": ["eIF4F", "eIF4E", "EIF4E"],
    "cyclind": ["cyclin D", "cyclin D1", "CCND1", "D-type cyclins", "D-type cyclin"],
    "cyclind1": ["cyclin D1", "CCND1", "cyclin D"],
    "cyclin e1": ["cyclin E", "CCNE1"],
    "cyclin d1": ["cyclin D", "CCND1"],
    "cyce_cdk2": ["cyclin E-CDK2", "cyclin E/CDK2", "CCNE/CDK2", "cyclin E/A-CDK2", "CDK2"],
    "cycd_cdk46": ["cyclin D-CDK4/6", "cyclin D/CDK4/6", "CDK4/6", "cyclin D"],
    "cycd_cdk4/6": ["cyclin D-CDK4/6", "cyclin D/CDK4/6", "CDK4/6", "cyclin D"],
    "cdk46": ["CDK4/6", "CDK4", "CDK6"],
    "cdk4": ["CDK4/6"],
    "cdk6": ["CDK4/6"],
    "prb": ["Rb", "RB1", "retinoblastoma protein", "retinoblastoma", "pRB"],
    "prb1": ["Rb", "RB1", "retinoblastoma protein", "pRb"],
    "e2f": ["E2F1", "E2Fs"],
    "p21": ["CDKN1A", "p21Cip1", "p21CIP1", "p21Waf1", "Cip1"],
    "p27": ["CDKN1B", "p27Kip1", "p27KIP1", "Kip1"],
    "p21_p27": ["p21", "p27", "p21/p27", "CDKN1A", "CDKN1B"],
    "foxo3": ["FOXO3A", "FOXO3a"],
    "myc": ["c-Myc", "c-MYC", "Myc"],
    "nos3": ["eNOS", "endothelial NOS"],
    "no": ["nitric oxide"],
    "ip3": ["inositol 1,4,5-trisphosphate", "InsP3"],
    "itpr": ["IP3R", "IP3Rs", "IP3 receptor"],
    "plcb": ["PLCbeta", "PLCB1", "PLCbeta4", "phospholipase C beta"],
    "dag": ["diacylglycerol"],
    "ca2": ["Ca2+", "calcium"],
    "calm": ["calmodulin", "CaM"],
    "pka": ["protein kinase A", "PRKACA"],
    "creb": ["CREB1"],
    "gnas": ["Galphas", "Gs"],
    "adcy": ["adenylate cyclase", "adenylyl cyclase", "ADCY2", "ADCY1"],
    "e2": ["estradiol", "17beta-estradiol", "estrogen"],
    "gper1": ["GPER", "GPR30"],
    "sos": ["SOS1", "Son of sevenless"],
    "shc": ["Shc", "SHC1"],
    "grb2": ["Grb2"],
    "pim": ["PIM1", "PIM2", "PIM3", "PIM kinases"],
    "sgk1": ["SGK"],
    "bad": ["Bad"],
    "bclxl": ["BCL-XL", "Bcl-xL", "BCL2L1"],
    "bcl2": ["Bcl-2", "BCL-2"],
    "igf1r": ["IGF-1R", "IGF1 receptor", "insulin-like growth factor 1 receptor"],
    "krt": ["K18", "KRT18", "keratin"],
    "ap1": ["AP-1", "c-Fos", "FOS"],
    "rara": ["RARalpha", "RAR-alpha"],
    "sp1": ["Sp1"],
    "tff1": ["pS2"],
    "girk": ["GIRK channels", "Kir3"],
    "gnai": ["Galphai", "Gi"],
    "oprm1": ["mu-opioid receptor", "MOP receptor", "MOR"],
}

# words in a node's description that are never useful as a name on their own
_ENGLISH = {"no", "bad", "mor", "cam", "not", "via", "gs", "gi", "er", "e2", "rb", "neu"}
_STOP_NAMES = {"protein", "receptor", "kinase", "complex", "family", "transcript", "gene expression", "mrna"}


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    for g, w in GREEK.items():
        t = t.replace(g, w)
    return re.sub(r"[\u2010-\u2015\u2212]", "-", t).replace("\u00a0", " ")


def base_id(nid: str) -> str:
    """Level copies and forms share names: RAS_3 -> RAS, HER2_3_2 -> HER2_3, PDK1_pm -> PDK1."""
    nid = re.sub(r"_\d$", "", nid)
    return re.sub(r"_(pm|T)$", "", nid)


def variants(name: str) -> List[str]:
    n = normalize(name).strip()
    out = {n}
    out.add(n.replace("-", ""))
    out.add(n.replace("-", " "))
    m = re.fullmatch(r"([A-Za-z]+)(\d+)", n)
    if m:
        out.add(f"{m.group(1)}-{m.group(2)}")
    if n.lower().startswith("c-"):
        out.add(n[2:])
    return [v for v in out if len(v) >= 2]


@dataclass
class Node:
    id: str
    names: List[str]

    def patterns(self) -> List[re.Pattern]:
        pats = []
        for nm in sorted({v for n in self.names for v in variants(n)}, key=len, reverse=True):
            if nm.lower() in _STOP_NAMES:
                continue
            # exact case only where a name is also an English word or very short (NO, ER, BAD, CaM)
            flags = 0 if (len(nm) <= 2 or nm.lower() in _ENGLISH) else re.I
            pats.append(re.compile(r"(?<![A-Za-z0-9])(?:p-)?" + re.escape(nm) + r"(?:s)?(?![A-Za-z0-9])", flags))
        return pats


def node_from_label(nid: str, means: str = "") -> Node:
    """A node from an id and a 'means' string such as 'HER2_3, ERBB2, Receptor tyrosine-protein kinase erbB-2'."""
    names = [nid, base_id(nid)] + [p.strip() for p in means.split(",") if p.strip()]
    for key in (nid.lower(), base_id(nid).lower()) + tuple(p.strip().lower() for p in means.split(",")[:2]):
        names += ALIASES.get(key, [])
    seen, out = set(), []
    for n in names:
        n2 = n.strip()
        if n2 and n2 not in seen and not re.fullmatch(r".*_\d", n2):
            seen.add(n2)
            out.append(n2)
    # mRNA / transcript names add the gene symbol
    return Node(nid, out)


def nodes_from_model_json(path: str) -> Tuple[List[Node], list]:
    """Nodes and rules from a genrule.sbml .json export. Level copies and forms (RAS_2, PDK1_pm)
    are folded into their base node, since a sentence names the protein, not its level."""
    from .rules import parse_rule
    with open(path) as f:
        d = json.load(f)
    ids = {n["id"] for n in d["nodes"]}
    out, rules = [], []
    for n in d["nodes"]:
        rules += [parse_rule(r, allow_self=True) for r in n.get("rules", [])]
        if base_id(n["id"]) != n["id"] and base_id(n["id"]) in ids:
            continue
        means = ", ".join([n["id"]] + [t for t in n.get("synonyms", [])[:12] if len(t) <= 40])
        out.append(node_from_label(n["id"], means))
    return out, rules


# ---------------------------------------------------------------- sentences and mentions

_ABBREV = r"(?:e\.g|i\.e|et al|Fig|Figs|vs|ca|approx|Ref|No)\."


def split_sentences(text: str) -> List[str]:
    t = normalize(text)
    t = re.sub(_ABBREV, lambda m: m.group(0).replace(".", "<DOT>"), t)
    parts = re.split(r"(?<=[.!?])(?:\[[\d,\s-]+\]|\d+(?:[,-]\d+)*)?\s+(?=[A-Z(\[])", t)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def clauses(sentence: str) -> List[str]:
    """Split where a sentence joins independent statements: ';', ', while', ', whereas', ', but'."""
    parts = re.split(r";\s+|,\s+(?:while|whereas|but|although)\s+|\s+whereas\s+", sentence)
    return [p for p in parts if p.strip()]


def mentions(sentence: str, node: Node) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for p in node.patterns():
        for m in p.finditer(sentence):
            if not any(s <= m.start() < e or s < m.end() <= e for s, e in spans):
                spans.append((m.start(), m.end()))
    return sorted(spans)


# ---------------------------------------------------------------- triggers

UP = r"restor\w*|upregulat\w*|up-regulat\w*|increas\w*|induc\w*|elevat\w*|produc\w*|generat\w*|synthes\w*|expression|transcription\w*|transcribe\w*|conversion\w* (?:of \S+ )?to|stimulates? (?:the )?(?:transcription|expression)\w*|enhanc\w* (?:the )?(?:expression|levels?|transcription)|accumulat\w*|stabiliz\w*|regulated by"
DOWN = r"downregulat\w*|down-regulat\w*|suppress\w*|repress\w*|decreas\w*|reduc\w*|lower\w*|degrad\w*|ubiquitin\w*|destabiliz\w*|inhibits? (?:the )?(?:kinase )?activity|directly inhibit\w*"
ACT = r"activat\w*|phosphorylat\w*|stimulat\w*|recruit\w*|trigger\w*|promot\w*|driv\w*|enhanc\w*|potentiat\w*|catalyz\w*|cleav\w*|initiat\w*|engag\w*"
INH = r"inhibit\w*|block\w*|inactivat\w*|antagoni\w*|attenuat\w*|impair\w*|abrogat\w*|prevent\w*"
SYMMETRIC = r"bind\w*|bound|interact\w*|form\w* (?:a )?complex\w*|heterodimeri\w*|dimeri\w*|associat\w* with|crosstalk|cross-talk|complex\w* with"
NEUTRAL = r"bind\w*|bound|interact\w*|crosstalk|cross-talk|regulat\w*|modulat\w*|mediat\w*|target\w*|control\w*|form\w* (?:a )?complex\w*|heterodimeri\w*|dimeri\w*|associat\w* with|couple\w*"
TRIGGER = re.compile(rf"\b(?:{DOWN}|{UP}|{ACT}|{INH}|{NEUTRAL})", re.I)
NEG = re.compile(r"\b(?:not|no|never|fails? to|failed to|without|unable to|cannot|neither|nor)\b", re.I)
LIST_ONLY = re.compile(r"^[\s,;/()]*(?:(?:and|or|as well as|including|such as|e\.g\.|vs\.?)[\s,;/()]*)*$", re.I)


def classify(trigger: str) -> Tuple[str, str]:
    """Trigger word -> (effect, q2). effect: activates / inhibits / increases / decreases / regulates."""
    t = trigger.lower()
    if re.fullmatch(DOWN, t, re.I) or re.match(rf"(?:{DOWN})", t, re.I):
        return "decreases", "decreases"
    if re.match(rf"(?:{UP})", t, re.I):
        return "increases", "increases"
    if re.match(rf"(?:{INH})", t, re.I):
        return "inhibits", "not stated"
    if re.match(rf"(?:{ACT})", t, re.I):
        return "activates", "not stated"
    return "regulates", "not stated"


AMOUNT_UP = re.compile(r"\b(?:upregulat\w*|up-regulat\w*|increas\w*|induc\w*|elevat\w*|produc\w*|generat\w*|synthes\w*|conversion\w* of [\w-]+ to|transcription|expression|levels?)\b", re.I)
AMOUNT_DOWN = re.compile(r"\b(?:downregulat\w*|down-regulat\w*|suppress\w*|repress\w*|decreas\w*|reduc\w*|lower\w*|degrad\w*|ubiquitin\w*|destabiliz\w*|loss of)\b", re.I)


def amount(sentence: str, first: Tuple[int, int], second: Tuple[int, int]) -> Optional[str]:
    """Q2 from amount words between the two mentions, or right after the second one:
    'A suppresses the expression of B' -> decreases ; 'A drives B transcription' -> increases.
    'transcription factor' and '... pathway' are names, not amounts."""
    between = sentence[first[1]:second[0]]
    w = re.search(r",?\s*which\s+", between)
    if w:
        between = between[w.end():]                      # only the clause that names B
    after = re.match(r"\s*(?:[\w-]+\s+)?(transcription|expression|levels?|mRNA|production|synthesis)\b(?!\s+(?:factor|pathway))",
                     sentence[second[1]:second[1] + 40], re.I)
    names = re.compile(r"\s+(?:factor|pathway|signal\w*|program\w*|machinery)", re.I)
    for rx, val in ((AMOUNT_DOWN, "decreases"), (AMOUNT_UP, "increases")):
        for m in rx.finditer(between):
            if not names.match(between[m.end():]):
                return val
    if after:
        pre = between.lower()
        if AMOUNT_DOWN.search(pre) or re.search(r"\b(?:inhibit|block|suppress|repress)\w*", pre):
            return "decreases"
        return "increases"
    return None


@dataclass
class Finding:
    sentence: str
    trigger: str
    effect: str          # activates / inhibits / increases / decreases / regulates / links
    q2: str              # increases / decreases / not stated
    direction: str       # forward (A affects B) / reverse (B affects A) / undirected
    pattern: str


PERTURB = r"loss|deletion|depletion|knockdown|knock-down|knockout|silencing|inhibition|blockade|ablation|inactivation|deficiency|downregulation|down-regulation"
_AMOUNT_NOUN = r"expression|transcription|levels?|activity|activation|phosphorylation|signal\w*"


def _perturbed(s: str, a: Tuple[int, int]) -> Optional[int]:
    """Where the text after 'loss of A' / 'A knockdown' starts, if A is named as lost or blocked."""
    if re.search(rf"\b(?:{PERTURB})\s+of\s+(?:the\s+)?(?:\w+\s+)?$", s[:a[0]], re.I):
        return a[1]
    m = re.match(rf"\s*-?\s*(?:{PERTURB})\b", s[a[1]:], re.I)
    if m:
        return a[1] + m.end()
    return None


def _between_ok(between: str, max_words: int = 30) -> bool:
    return len(between.split()) <= max_words


def _find(sentence: str, a: Tuple[int, int], b: Tuple[int, int]) -> Optional[Finding]:
    """One relation between mention a (agent) and mention b (target), if the sentence states it."""
    s = sentence
    first, second = (a, b) if a[0] < b[0] else (b, a)
    between = s[first[1]:second[0]]
    if not _between_ok(between):
        return None
    after_a = s[a[1]:a[1] + 40]
    # A-mediated / A-induced / A-dependent <trigger> of B
    m = re.match(r"\s*-?\s*(?:mediated|induced|dependent|driven|triggered|stimulated)\b", after_a, re.I)
    if m and a[0] < b[0]:
        t = TRIGGER.search(s[a[1] + m.end():b[0]])
        word = t.group(0) if t else m.group(0).strip("- ")
        eff, q2 = classify(word)
        return Finding(s, word, eff, q2, "forward", "A-mediated ... B")
    # axis / complex / pair:  A/B axis, A-B signalling, A/B complex
    if LIST_ONLY.match(between) is None and re.fullmatch(r"\s*[-/]\s*", between):
        tail = s[second[1]:second[1] + 30]
        if re.match(r"\s*(?:-|/)?\s*(?:\w+\s+){0,1}(?:axis|signal\w*|pathway|cascade|complex\w*|heterodimer\w*|interaction)", tail, re.I):
            return Finding(s, between.strip() + tail.split()[0] if tail.split() else between, "links", "not stated", "undirected", "A/B axis")
    if LIST_ONLY.match(between):
        return None
    # loss / knockdown / inhibition of A ... B: the effect of A is the opposite of what its loss does
    pert = _perturbed(s, a)
    if pert is not None:
        if a[0] > b[0]:
            return None
        rest = s[pert:b[0]]
        if NEG.search(rest):
            return None                                  # 'PTEN loss did not change AKT'
        trig_r = [t for t in TRIGGER.finditer(rest) if not re.fullmatch(PERTURB, t.group(0), re.I)]
        if not trig_r:
            return None
        word = trig_r[-1].group(0)
        eff, q2 = classify(word)
        flip = {"activates": "inhibits", "inhibits": "activates", "increases": "decreases", "decreases": "increases"}
        if eff not in flip:
            return None
        pw = re.search(rf"\b(?:{PERTURB})\b", s[max(0, a[0] - 30):pert], re.I)
        return Finding(s, f"{pw.group(0).lower() if pw else 'loss'} ... {word}", flip[eff], {"increases": "decreases", "decreases": "increases"}.get(q2, q2),
                       "forward", "perturbation of A")
    # 'A ..., which <verb> B': B belongs to the relative clause, about whatever stands before 'which'
    m = re.search(r",?\s*which\s+", between)
    if m and first == a:
        pre_w = between[:m.start()]
        pre_trig = [t for t in TRIGGER.finditer(pre_w) if not re.fullmatch(_AMOUNT_NOUN, t.group(0), re.I)]
        if pre_trig or len(pre_w.split()) > 2:
            return None                                  # A acts on something else; B is one step further
        between = " " + between[m.end():]
    # downstream / upstream
    if re.search(r"\bdownstream (?:of|from)\b", between, re.I) or re.search(r"\bupstream of\b", between, re.I):
        down = re.search(r"\bdownstream\b", between, re.I) is not None
        # 'B ... downstream of A'  => A affects B ;  'A ... upstream of B' => A affects B
        agent_first = (first == a)
        forward = (not agent_first) if down else agent_first
        return Finding(s, "downstream of" if down else "upstream of", "regulates", "not stated",
                       "forward" if forward else "reverse", "downstream/upstream")
    if first == a and re.match(r"\s*(?:,\s*)?and\s+(?:\w+ly\s+)?", between) and \
            TRIGGER.match(re.sub(r"^\s*(?:,\s*)?and\s+(?:\w+ly\s+)?", "", between)):
        return None                                      # 'X binds A and blocks B': A is not the subject
    if first == a:
        co = list(re.finditer(r"\s(?:,\s*)?and\s+(?:\w+ly\s+)?(?=" + TRIGGER.pattern[2:] + ")", between, re.I))
        if co and TRIGGER.search(between[:co[-1].start()]):
            prev = [t.group(0) for t in TRIGGER.finditer(between[:co[-1].start()])]
            if any(re.fullmatch(f"(?:{SYMMETRIC})", w, re.I) for w in prev) or \
                    len(between[:co[-1].start()].split()) > 1:
                between = between[co[-1].start():]      # 'A binds X and blocks B': the verb next to B
    trig = list(TRIGGER.finditer(between))
    if len(trig) > 1 and re.fullmatch(_AMOUNT_NOUN, trig[0].group(0), re.I) and not between[:trig[0].start()].strip():
        trig = trig[1:]                                  # 'cyclin D1 expression drives ...': expression is A's, not the link
    if not trig and first == a and re.search(r"\b(?:leads?|led|results?|resulted)\s+(?:to|in)\b|\bcaus\w*", between, re.I) \
            and not NEG.search(between):
        m = re.match(rf"\s*(?:{_AMOUNT_NOUN})\b", s[b[1]:], re.I)
        if m:                                            # 'A leads to constitutive B activation'
            eff, q2 = classify(m.group(0).strip())
            if eff == "regulates" or m.group(0).strip().lower().startswith(("activ", "phosph", "signal")):
                eff, q2 = "activates", "not stated"
            return Finding(s, m.group(0).strip(), eff, q2, "forward", "A leads to B <noun>")
    if not trig:
        # 'activation of B by A': the trigger noun stands right before the first mention
        m = re.search(r"\b([A-Za-z-]+(?:tion|sion|ment|ing))\s+of\s+(?:the\s+)?$", s[:first[0]], re.I)
        if m and TRIGGER.match(m.group(1)) and re.fullmatch(r"\s*(?:\([^)]*\)\s*)?by\s+(?:the\s+)?", between, re.I) and first == b:
            eff, q2 = classify(m.group(1))
            return Finding(s, m.group(1), eff, q2, "forward", "nominal of-by")
        return None
    # 'B ... activated by A' : a participle directly followed by 'by' is passive whatever comes first
    for t2 in trig:
        if re.match(r"(?:ed|en)$", t2.group(0)[-2:]) and re.fullmatch(r"\s+(?:\w+\s+)?by\s+(?:the\s+)?", between[t2.end():]):
            eff, q2 = classify(t2.group(0))
            if not NEG.search(between[max(0, t2.start() - 25):t2.start()]):
                return Finding(s, t2.group(0), eff, q2, "forward" if first == b else "reverse", "passive participle")
    t = trig[0]
    # 'A phosphorylates and inhibits B': coordinated verbs act together; an inhibitory one decides
    for t2 in trig[1:]:
        if re.fullmatch(r"\s*(?:,\s*)?(?:and|or|,)\s*(?:\w+ly\s+)?", between[t.end():t2.start()]) and \
                classify(t2.group(0))[0] in ("inhibits", "decreases"):
            t = t2
            break
    word = t.group(0)
    pre = between[:trig[0].start()]
    if re.match(rf"(?:{SYMMETRIC})$", word, re.I) and not NEG.search(pre[-25:]):
        return Finding(s, word, "links", "not stated", "undirected", "binding / complex")
    neg = NEG.search(pre[-25:]) is not None
    if neg:
        return None
    eff, q2 = classify(word)
    rest = between[t.end():]
    passive = re.search(r"\b(?:is|are|was|were|be|been|being|gets?)\s+(?:\w+ly\s+)?$", pre) is not None or \
        (word.lower().endswith("ed") and re.search(r"\bby\b", rest, re.I) is not None)
    nominal = re.match(r"(?:ion|ation)s?$", word[-5:], re.I) is not None or word.lower().endswith(("tion", "sion"))
    if nominal and re.fullmatch(r"\s*by\s+(?:the\s+)?", rest, re.I) and not pre.strip():
        # 'B phosphorylation by A'
        return Finding(s, word, eff, q2, "forward" if first == b else "reverse", "nominal by")
    if nominal and re.search(r"\bof\b", rest, re.I) and re.search(r"\bby\s+(?:the\s+)?$", rest, re.I):
        # 'activation of B by A'
        forward = first == b
        return Finding(s, word, eff, q2, "forward" if forward else "reverse", "nominal of-by")
    if passive and re.search(r"\b(?:by|through|via)\s+(?:the\s+)?(?:\S+\s+){0,2}$", rest, re.I):
        forward = first == b
        return Finding(s, word, eff, q2, "forward" if forward else "reverse", "passive")
    if word.lower().endswith(("ed",)) and not re.search(r"\b(?:has|have|had)\s+$", pre) and first == b and not rest.strip(" ,"):
        # 'B activated ... A' rare; treat as weak forward reading of passive participle
        pass
    forward = first == a
    return Finding(s, word, eff, q2, "forward" if forward else "reverse", "active")


def _find_with_amount(sentence: str, a, b) -> Optional[Finding]:
    f = _find(sentence, a, b)
    if f and f.direction == "forward" and f.effect != "links" and f.pattern != "perturbation of A":
        first, second = (a, b) if a[0] < b[0] else (b, a)
        q = amount(sentence, first, second)
        if q:
            f.q2 = q
    return f


def same_entity(a: Node, b: Node) -> bool:
    """Level copies of one node (RAS_2 / RAS_3, PTEN_T / PTEN_T_2) are not an interaction.
    A transcript and its protein (BCL2_T -> BCL2) are different nodes."""
    lv = lambda x: re.sub(r"_\d$", "", x)
    if lv(a.id).lower() == lv(b.id).lower():
        return True
    rest_a, rest_b = [n.lower() for n in a.names[1:]], [n.lower() for n in b.names[1:]]
    return bool(rest_a) and rest_a == rest_b


@dataclass
class Judgement:
    q1: str
    q2: str
    effect: str = ""
    direction: str = ""
    evidence: str = ""
    trigger: str = ""
    pattern: str = ""
    reverse_only: bool = False


def judge(passage: str, a: Node, b: Node) -> Judgement:
    """Does the passage state that A affects B, and how? Picks the best forward finding;
    a finding with a direction word (increase/decrease) wins over a bare link."""
    if same_entity(a, b):
        return Judgement("No", "not stated", pattern="same entity")
    best: Optional[Finding] = None
    reverse: Optional[Finding] = None
    for sent in (c for x in split_sentences(passage) for c in clauses(x)):
        ma, mb = mentions(sent, a), mentions(sent, b)
        for x in ma:
            for y in mb:
                if x == y or (x[0] < y[1] and y[0] < x[1]) or sent[x[0]:x[1]].lower() == sent[y[0]:y[1]].lower():
                    continue          # the same words cannot name both nodes
                f = _find_with_amount(sent, x, y)
                if f is None:
                    continue
                if f.direction == "reverse":
                    reverse = reverse or f
                    continue
                rank = {"increases": 3, "decreases": 3, "activates": 2, "inhibits": 2}.get(f.effect, 1)
                if best is None or rank > {"increases": 3, "decreases": 3, "activates": 2, "inhibits": 2}.get(best.effect, 1):
                    best = f
    if best:
        return Judgement("Yes", best.q2, best.effect, best.direction, best.sentence, best.trigger, best.pattern)
    if reverse:
        return Judgement("No", "not stated", reverse.effect, "reverse", reverse.sentence, reverse.trigger, reverse.pattern, True)
    return Judgement("No", "not stated")


# ---------------------------------------------------------------- open extraction + model check

@dataclass
class Interaction:
    a: str
    b: str
    effect: str
    q2: str
    trigger: str
    sentence: str
    model: str = ""      # supported / opposite sign / not in model


def _resolve(sent: str, found):
    """When two nodes claim the same words ('AKT' for AKT and for PRAS40's alias AKT1S1? no: for
    p21 and p21_p27), keep the node whose own id is that word, else the one with the longer match."""
    owner = {}
    for n, spans in found:
        for sp in spans:
            word = sent[sp[0]:sp[1]].lower()
            cur = owner.get(sp)
            score = (word == n.id.lower() or word == base_id(n.id).lower(), sp[1] - sp[0])
            if cur is None or score > cur[0]:
                owner[sp] = (score, n)
    res = []
    for n, spans in found:
        keep = [sp for sp in spans if owner[sp][1] is n]
        if keep:
            res.append((n, keep))
    return res


def extract(passage: str, nodes: Sequence[Node]) -> List[Interaction]:
    """Every pair of known nodes the passage links, in the direction stated."""
    out: List[Interaction] = []
    for sent in (c for x in split_sentences(passage) for c in clauses(x)):
        found = [(n, mentions(sent, n)) for n in nodes]
        found = _resolve(sent, found)
        found = [(n, m) for n, m in found if m]
        # one node per surface span: prefer the node whose base id is the mention itself
        for i, (na, ma) in enumerate(found):
            for nb, mb in found:
                if na is nb or same_entity(na, nb):
                    continue
                for x in ma:
                    for y in mb:
                        if (x[0] < y[1] and y[0] < x[1]) or sent[x[0]:x[1]].lower() == sent[y[0]:y[1]].lower():
                            continue
                        f = _find_with_amount(sent, x, y)
                        if f and f.direction == "undirected" and x[0] > y[0]:
                            continue      # report a binding / complex once, in reading order
                        if f and f.direction in ("forward", "undirected"):
                            it = Interaction(na.id, nb.id, f.effect, f.q2, f.trigger, sent)
                            if not any(o.a == it.a and o.b == it.b and o.sentence == sent for o in out):
                                out.append(it)
    return out


def atom(node_id: str) -> str:
    """An engine atom for a node id: CDK4/6 -> CDK4_6, NF-kB -> NF_kB, cyclin D -> cyclin_D."""
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", node_id)).strip("_")


def as_rule(inter: "Interaction") -> Tuple[str, Optional[str]]:
    """(arrow form, engine rule or None). A activates B -> 'A -> B'; A inhibits B -> '~A -> B'
    (B is on when A is off, the way an inhibitor enters a Boolean rule). An undirected or
    unsigned link gets no rule."""
    a, b = atom(inter.a), atom(inter.b)
    if inter.effect in ("activates", "increases"):
        return f"{inter.a} → {inter.b}", f"{a} -> {b}"
    if inter.effect in ("inhibits", "decreases"):
        return f"{inter.a} ⊣ {inter.b}", f"~{a} -> {b}"
    return f"{inter.a} — {inter.b}", None


def sign_graph(model_rules: Iterable) -> Dict[str, Dict[str, set]]:
    """Signed influence graph of the model, level copies and forms folded into their base node."""
    g: Dict[str, Dict[str, set]] = {}
    for r in model_rules:
        h = base_id(r.head)
        for l in r.body:
            a = base_id(l.atom)
            if a != h:
                g.setdefault(a, {}).setdefault(h, set()).add(1 if l.positive else -1)
    return g


def check(inter: Interaction, model_rules: Iterable, max_steps: int = 3) -> str:
    """Compare a found link with the model: a direct rule, or a path of up to max_steps signed
    edges (signs multiply: AKT -| TSC -| mTORC1 means AKT activates mTORC1)."""
    g = model_rules if isinstance(model_rules, dict) else sign_graph(model_rules)
    a, b = base_id(inter.a), base_id(inter.b)
    want = {"activates": 1, "increases": 1, "inhibits": -1, "decreases": -1}.get(inter.effect)
    paths = {}                                     # sign -> shortest path
    frontier = [(a, 1, [a])]
    for _ in range(max_steps):
        nxt = []
        for node, sign, path in frontier:
            for t, signs in g.get(node, {}).items():
                if t in path:
                    continue
                for sg in signs:
                    p = path + [t]
                    if t == b:
                        paths.setdefault(sign * sg, p)
                    else:
                        nxt.append((t, sign * sg, p))
        frontier = nxt
        if paths:
            break
    if not paths:
        return "not in model"
    def show(sign):
        p = paths[sign]
        return "direct rule" if len(p) == 2 else "via " + " > ".join(p[1:-1])
    if want is None:
        return "linked in model (" + "; ".join(show(sg) for sg in paths) + ")"
    if want in paths:
        return f"supported by model ({show(want)})"
    return f"opposite sign in model ({show(-want)})"

def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Find model interactions stated in a literature passage.")
    ap.add_argument("passage", help="text, or @file.txt")
    ap.add_argument("--model", required=True, help="genrule.sbml .json export")
    a = ap.parse_args(argv)
    text = open(a.passage[1:]).read() if a.passage.startswith("@") else a.passage
    nodes, rules = nodes_from_model_json(a.model)
    g = sign_graph(rules)
    for it in extract(text, nodes):
        print(f"{it.a} {it.effect} {it.b}  [{check(it, g)}]  trigger '{it.trigger}', Q2 {it.q2}")
        print(f"    {it.sentence}")


if __name__ == "__main__":
    main()
