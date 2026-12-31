# SPDX-License-Identifier: MIT
"""Read many rule texts, one at a time. Deterministic; no language model.

Each text is read on its own, so one that cannot be read never stops the rest. The rules it
states are then added to one growing rule set, with the same checks as the chat: a rule already
there is a duplicate, and a rule that would break the engine's negation limit is left out and
says why.

    for row in read_texts(["If A then B.", "B causes C"], mode="plain"): ...

Modes:  plain       everyday sentences (genrule.sentences) or engine syntax 'a & ~b -> c'
        literature  sentences about genes acting on each other (genrule.literature)
A text that starts with 'rule:' or 'evidence:' picks its own mode, as in the chat.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from .chat import Session
from .cnl import CNLError, parse_cnl_rule, say_rule
from .names import COMMON, rewrite
from .rules import Literal, Rule, parse_rule
from .sentences import has_connective, rules_from_text

MODES = ("plain", "literature")
_PREFIX = re.compile(r"^(rule|evidence)\s*:\s*", re.I)

# 'HR+', 'HER2-negative', 'HER2-low' name a tumour or cell type; they do not say what the gene does
_STATUS = re.compile(r"\b[A-Za-z][A-Za-z0-9/]*(?:\+(?!\w)|[-\u2010-\u2013\u2212 ](?:negative|positive|(?:ultra-?)?low)\b)"
                     r"|\b[A-Z][A-Z0-9]{2,}(?=\s+neurons?\b)")
# 'IGF-1R', 'IRS-1': papers hyphenate symbols that HGNC writes without one
_HYPHEN = re.compile(r"(?<![\w-])([A-Za-z]{2,}\d*)-(\d+[A-Za-z]?)(?![\w-])")
_NOT_HGNC = {"COX-1": "PTGS1", "COX-2": "PTGS2"}      # without the hyphen these are mitochondrial genes
# 'IR' is the insulin receptor only beside its relatives; it is also ionizing radiation and insulin resistance
_IR_YES = re.compile(r"\b(?:insulin receptor|IGF-?1R|IRS-?[12])\b", re.I)
_IR_NO = re.compile(r"\b(?:insulin resistan\w+|ioni[sz]ing|irradiat\w*|radiation|Gy)\b", re.I)
# 'enhancing sensitivity to insulin and IGF-1': what a cell is sensitive to is not acted upon
_SENSITIVE = re.compile(r"\b((?:sensitivity|responsiveness)\s+to\s+)(?:(?!\s(?:by|via|through|which|that)\b)[^,;.()\[\]])+", re.I)
# 'Decreased A levels lead to ...' says what losing A does; the reader knows 'loss of A'
_LESS = r"(?:decreased|reduced|lower|low|diminished|lowered)"
_AMOUNT = r"(?:protein\s+|mRNA\s+)?(?:levels?|expression|activity|abundance)"
_THEN = (r"(?=\s+(?:\w+ly\s+)?(?:leads?|led|results?|resulted|causes?|caused|increases?|decreases?|reduces?|enhances?|"
         r"promotes?|activates?|inhibits?|suppresses|upregulates?|downregulates?|induces?|raises?|lowers?)\b)")
_LESS_A = re.compile(rf"(^|[.;:,]\s+|\b(?:that|while|whereas|and|but)\s+)(?:the\s+)?{_LESS}\s+"
                     rf"(?:{_AMOUNT}\s+of\s+([\w/-]+)|([\w/-]+)\s+{_AMOUNT}){_THEN}", re.I)
_HIGHER = re.compile(r"\b((?:leads?|led|leading)\s+to|(?:results?|resulted|resulting)\s+in|caus(?:es?|ed|ing))\s+(?:higher|greater|elevated)\b", re.I)
# after a loss the word next to B decides, so 'loss of A leads to decreased expression of B' must
# end in 'decreased', not in 'expression'
_LOSS_THEN = re.compile(rf"(\b(?:loss|deletion|depletion|knockdown|knockout|silencing|inhibition|deficiency)\b[^.;]*?"
                        rf"\b(?:increased|decreased|reduced|lower|elevated|enhanced|diminished))\s+{_AMOUNT}\s+of\b", re.I)
# In 'HER2 expression and EGFR status were measured' the noun is the only link word, and it states
# no action. It does in 'expression of B by A', 'A-induced expression', 'A leads to B expression'
# and 'A activation of B'.
_NOUN = re.compile(r"expression|transcription|levels?|activity|activation|phosphorylation|signal\w*", re.I)
_ACTS = re.compile(rf"\b(?:{_NOUN.pattern})\b.*\bby\b|-\s?(?:mediated|induced|dependent|driven|triggered|stimulated)\b"
                   r"|\b(?:leads?|led|results?|resulted|resulting)\s+(?:to|in)\b|\bcaus\w*|\b(?:activation|phosphorylation)\s+of\b", re.I)
_AGENT = r"mediated|induced|dependent|driven|triggered|stimulated|catalyzed"


def _loose(name: str) -> str:
    """A pattern for `name` that lets a Greek letter stand apart: 'IL-1beta', 'IL-1 beta', 'IL-1-beta'."""
    return re.sub(r"(?<=\w)(?:\\[- ])?(alpha|beta|gamma|delta|epsilon|zeta|theta)", r"[- ]?\1", re.escape(name))


_COMMON_KEY = {re.sub(r"[- ]", "", k): v for k, v in COMMON.items()}
_COMMON_RE = re.compile(r"(?<![\w-])(?:p-)?(" + "|".join(_loose(k) for k in sorted(COMMON, key=len, reverse=True))
                        + rf")(?!\w|-(?!(?:{_AGENT})\b)|\s+receptors?\b)", re.I)
_SUFFIX = re.compile(rf"(?<=\w)-(?=(?:{_AGENT})\b)")      # 'GSK3B-mediated' hides GSK3B from the lexicon

# What a modification or a binding does to B is often said afterwards: 'phosphorylation of B by A
# causes its inactivation', 'A binds B and prevents its activation', 'A targets B for degradation'.
_LESS_NOUN = (r"inactivation|inhibition|repression|degradation|destruction|proteolysis|turnover|destabili[sz]ation|"
              r"ubiquitination|ubiquitylation|down-?regulation|nuclear (?:exclusion|export)|cytoplasmic (?:retention|sequestration)")
_MORE_NOUN = (r"activation|activity|stability|stabili[sz]ation|expression|accumulation|function|"
              r"nuclear (?:translocation|import|localization|accumulation)|"
              r"ability|capacity|(?:[\w-]+[- ])?binding(?:\s+(?:ability|activity|affinity|capacity))?|association|interaction|half-life|levels?|transactivation")
_CAUSE = (r"leads?\s+to|leading\s+to|led\s+to|results?\s+in|resulting\s+in|resulted\s+in|caus(?:es?|ed|ing)|"
          r"(?:promot|trigger|induc|enhanc|increas|stimulat|facilitat)(?:es?|s|ed|ing)?")
_STOP = r"(?:prevent|down[- ]?regulat|negatively\s+regulat|block|inhibit|impair|reduc|decreas|suppress|abolish|attenuat|abrogat|disrupt)(?:es?|s|ed|ing)?"
_ADJ = r"(?:(?:proteasomal|proteasome-\w+|proteasome-mediated|ubiquitin-\w+|rapid|subsequent|transcriptional|gene|kinase|catalytic)\s+){0,2}"
_WEAK_TRIGGER = re.compile(r"phosphorylat|inactivat|bind|bound|interact|associat|target|recruit|acetylat|regulat(?:e|i)|modulat|control|complex", re.I)


def _consequence(it, nodes) -> Optional[Tuple[bool, str]]:
    """(B goes up?, the word that says so) if the sentence states what A's action does to B, else None."""
    from .literature import mentions
    s, by_id = it.sentence, {n.id: n for n in nodes}
    a, b = mentions(s, by_id[it.a]), mentions(s, by_id[it.b])
    if not a or not b:
        return None
    end = max(a[0][1], b[0][1])
    others = [m[0] for n in nodes if n.id != it.b for m in mentions(s, n) if m[0] >= end]
    tail = s[end:min(others + [end + 140])].split(";")[0]
    if b[0][1] == end:                                    # 'targets B for degradation'
        m = re.match(rf"\s+for\s+{_ADJ}({_LESS_NOUN})\b", tail, re.I)
        if m:
            return False, m.group(1)
    its = "(?:its|their|" + "|".join(sorted({re.escape(s[x:y]) for x, y in b}, key=len, reverse=True)) + ")(?:'s)?"
    m = re.search(rf"\b(?:(?P<up>{_CAUSE})|(?P<down>{_STOP}))\s+(?:the\s+)?(?P<its>{its}\s+)?{_ADJ}"
                  rf"(?:(?P<less>{_LESS_NOUN})|(?P<more>{_MORE_NOUN}))\b(?!\s+of\b)", tail, re.I)
    if not m or len(tail[:m.start()].split()) > 8 or (m.group("down") and not m.group("its")):
        return None
    if b[0][1] == end and not tail[:m.start()].strip() and not re.search(r"ion$", it.trigger):
        return None                                       # '..., and B reduces its ...': B is the one acting
    if re.search(r"\b(?:not|no|without|fails?|failed|cannot)\b", tail[:m.start()], re.I):
        return None
    return bool(m.group("up")) == bool(m.group("more")), m.group("less") or m.group("more")


# 'A induces ubiquitination of B', 'A induces B phosphorylation, ubiquitylation and degradation'
_LOWERS = re.compile(rf"\b(?:{_CAUSE}|(?:mediat|catalyz|catalys|initiat|accelerat|driv|regulat|target)(?:es?|s|ed|ing|en)|through|via)\s+(?:[\w-]+\s+){{0,3}}?"
                     rf"(?:poly-?)?(?:{_LESS_NOUN})(?:\s*(?:,|and|,\s*and)\s+(?:[\w-]+\s+)?(?:{_LESS_NOUN}))*\s+of\s+(?:[\w-]+\s+){{0,3}}$", re.I)
_LOWERS_AFTER = re.compile(rf"(?:\s+(?:and|[\w-]+(?:tion|sion)|[A-Za-z]+\d+\w*|proteasomal|proteasome-\w+),?)*\s+(?:{_LESS_NOUN})\b", re.I)
_OF_KIND = re.compile(r"\b(?:effector|target|substrate|component|member|regulator|inhibitor|homolog(?:ue)?)s?\s+of\s+(?:the\s+)?$", re.I)
_WITHOUT = re.compile(r"\b(?:in|upon|with|by)\s+(?:the\s+)?(?:absence|loss|lack)\s+of\s+(?:the\s+)?$", re.I)
_THROUGH = re.compile(rf"\s*(?:{_AMOUNT}\s*)?(?:through|via|by)\s+(?:the\s+)?(?:\w+\s+)?(?:(?P<up>activat)|(?P<down>inhibit|inactivat|repress))(?:ing|(?:ion|ation)\s+of)\s+(?:the\s+)?", re.I)
_TOOL = re.compile(r"[- ](?:kinase\s+)?(?:inhibitors?|antagonists?|antibod\w+|siRNAs?|shRNAs?)\b", re.I)
_FINITE = r"(?:\w+ly\s+)?(?:activates|phosphorylates|inhibits|induces|suppresses|represses|promotes|stimulates|enhances|increases|decreases|reduces|blocks|binds)\b"


_FLIP = {"activates": "inhibits", "inhibits": "activates", "increases": "decreases", "decreases": "increases"}


def _between(it, nodes) -> Optional[bool]:
    """What the words between A and B, or right after B, say A does to B: True up, False down, None nothing."""
    from .literature import TRIGGER, classify, mentions
    s, by_id = it.sentence, {n.id: n for n in nodes}
    for x, y in mentions(s, by_id[it.b]):
        starts = [p for p in mentions(s, by_id[it.a]) if p[1] <= x]
        if not starts:
            continue
        gap = s[starts[-1][1]:x]
        if gap.count(",") and not re.search(r"\b(?:which|that)\b", gap):
            near = gap.rsplit(",", 1)[-1]
        else:
            near = gap
        if re.search(r"\b(?:not|no|without|prevent\w*|block\w*|inhibit(?!or)\w*|reduc\w*|decreas\w*|antagoni\w*|protect\w*|stabili\w*)\b", near, re.I):
            continue
        if _LOWERS.search(gap) or re.search(rf"\b(?:{_CAUSE})\s+(?:the\s+)?(?:[\w-]+\s*(?:,|and)\s+)*$", gap, re.I) and _LOWERS_AFTER.match(s[y:]):
            return False
        if re.match(r".{0,60}?\bto\s+(?:its|the|an)\s+inactive\b", s[y:]):
            return False                                  # 'converts B from its active to its inactive state'
    for x, y in mentions(s, by_id[it.b]):                 # 'A drives C while repressing B'
        for p in mentions(s, by_id[it.a]):
            m = re.search(rf"\b(?:while|and|but)\s+(?:\w+ly\s+)?({TRIGGER.pattern[2:]})\s+(?:the\s+)?(?:expression\s+of\s+)?$", s[p[1]:x], re.I) if p[1] <= x else None
            if m and not re.search(r"\b(?:not|no|by|which|that)\b", s[p[1]:x], re.I):
                e = classify(m.group(1))[0]
                return {"activates": True, "increases": True, "inhibits": False, "decreases": False}.get(e)
    return None


def _by_way_of(s: str, nodes) -> List[Tuple[str, str, bool]]:
    """'A increases B through activation of C': C acts on B, not B on C -> (C, B, up?)."""
    from .literature import TRIGGER, classify, mentions
    spots = sorted((x, y, n.id) for n in nodes for x, y in mentions(s, n))
    out = []
    for x, y, b in spots:
        for u, v, c in spots:
            m = _THROUGH.fullmatch(s[y:u]) if u > y and b != c else None
            verb = list(TRIGGER.finditer(s[max(0, x - 80):x])) if m else []
            up = {"activates": True, "increases": True, "inhibits": False, "decreases": False}.get(classify(verb[0].group(0))[0]) if verb else None
            if up is not None and not re.search(r"\b(?:not|no|cannot)\b", s[max(0, x - 80):x]):
                out.append((c, b, up == bool(m.group("up"))))
    return out


def _other_subject(it, nodes) -> bool:
    """'A ... C activates B': C acts on B; the sentence does not say that A does."""
    from .literature import LIST_ONLY, mentions
    s, by_id = it.sentence, {n.id: n for n in nodes}
    a, b = mentions(s, by_id[it.a]), mentions(s, by_id[it.b])
    others = [m for n in nodes if n.id not in (it.a, it.b) for m in mentions(s, n)]
    seen = False
    for x, y in b:
        for p in a:
            if p[1] > x:
                return False                              # B comes first: another reading
            subj = [c for c in others if p[1] <= c[0] and c[1] <= x and re.match(r"\s+" + _FINITE, s[c[1]:x])]
            if not subj or LIST_ONLY.match(s[p[1]:subj[-1][0]]) or re.search(r"(?:\band|,|/)\s*$", s[:subj[-1][0]]):
                return False
            seen = True
    return seen


_VERB = r"(?P<verb>(?:in)?activat|inhibit|(?:de)?stabili[sz]|repress|suppress|degrad|enhanc|stimulat|impair|block)"
_LINK = r"(?:\s*,)?\s*(?:and|or|which|that)?\s+(?:(?:\w+ly|thereby|thus|therefore|hence|then|in\s+turn)\s+)?"


def _stated(it, nodes) -> Optional[Tuple[bool, str]]:
    """What the same sentence says next to 'phosphorylates': 'and thereby activates B', '..., activating it',
    '..., promoting ligand-independent B activity'. None if it gives no outcome for B."""
    from .literature import mentions
    s, by_id = it.sentence, {n.id: n for n in nodes}
    up = lambda v: not re.match(r"inactiv|inhib|destab|repress|suppress|degrad|impair|block", v, re.I)
    names = "|".join(sorted({re.escape(s[x:y]) for x, y in mentions(s, by_id[it.b])}, key=len, reverse=True))
    if not names:
        return None
    others = [x for n in nodes if n.id != it.b for x, _ in mentions(s, n)]
    for p in re.finditer(r"\bphosphorylat\w*", s, re.I):
        m = re.match(rf"{_LINK}{_VERB}\w*\s+(?:of\s+)?(?:the\s+)?(?:{names})\b", s[p.end():], re.I) \
            or re.search(rf"\b{_VERB}\w*\s+and\s+$", s[:p.start()], re.I)
        if m:
            return up(m.group("verb")), m.group("verb") + "..."
        b = re.match(rf"[^;]{{0,60}}?\b(?:{names})\b", s[p.end():])
        if not b:
            continue
        end = p.end() + b.end()
        tail = s[end:min([x for x in others if x >= end] + [end + 140])].split(";")[0]
        m = re.match(rf"(?:\s+(?:at|on)\s+[^,]{{1,40}}?)?{_LINK}{_VERB}(?:es|s|ing)\s+(?:it|them|{names})\b", tail, re.I)
        if m:
            return up(m.group("verb")), m.group("verb") + "..."
        m = re.search(rf",\s+(?:thereby\s+|thus\s+)?(?:enabling|promoting|increasing|enhancing|allowing|(?P<down>reducing|decreasing|preventing|blocking|impairing))\s+"
                      rf"(?:[\w-]+\s+){{0,2}}?(?:its|{names})\s+(?:[\w-]+\s+){{0,2}}?(?:activation|activity|stability)\b", tail, re.I)
        if m:
            return not m.group("down"), m.group(0).split()[1]
    return None


def _afterwards(text: str, it, nodes) -> Optional[Tuple[bool, str]]:
    """'A phosphorylates B. This phosphorylation inhibits its activity': the effect is stated in another sentence."""
    from .literature import mentions, split_sentences
    node = {n.id: n for n in nodes}[it.b]
    sents = split_sentences(text)
    at = next((i for i, x in enumerate(sents) if it.sentence in x), None)
    if at is None:
        return None
    for i, x in enumerate(sents):
        names = "|".join(sorted({re.escape(x[p:q]) for p, q in mentions(x, node)}, key=len, reverse=True))
        subject = [r"(?:this|these|such)\s+(?:\w+\s+)?(?:phosphorylations?|modifications?)(?:\s+events?)?"] if i in (at, at + 1) else []
        if names:
            subject += [rf"phosphorylation\s+of\s+(?:{names})", rf"(?:{names})\s+phosphorylation", r"(?<!de)phosphorylation(?=\s+by\b)"]
        if i == at + 1:
            subject.append(r"phosphorylations?(?:\s+(?:on|at|of)\s+(?:these|this|those)\s+\w+)?")
        if not subject:
            continue
        if names and (m := re.search(rf"\b(?:phosphorylated\s+(?:{names})|(?:{names})\s+phosphorylated\s+by\s+[\w-]+)\s+(?:is|was)\s+(?:\w+ly\s+)?"
                                     r"(down-?regulated|degraded|inactivated|inhibited|destabili[sz]ed|inactive)\b", x, re.I)):
            return False, m.group(1)
        m = re.search(rf"\b(?:{'|'.join(subject)})\s+(?P<gap>(?:[\w()/-]+\s+){{0,8}}?)(?:(?P<up>{_CAUSE}|activat(?:es|ed))|(?P<down>{_STOP}))\s+(?P<rest>[^,;.]*)", x, re.I)
        if not m or re.search(r"\b(?:not|no|without|fails?|failed|cannot|nor|which|that|and)\b", m.group("gap"), re.I):
            continue
        rest = m.group("rest")
        first = min([p for n in nodes if n.id != it.b for p, _ in mentions(rest, n)] + [len(rest)])
        rest = rest[:first]                               # 'phosphorylation of B promotes C activation' is about C
        less = re.match(rf"(?:the\s+|its\s+)?(?:[\w-]+\s+){{0,2}}?(?:{_LESS_NOUN})\b", rest, re.I)
        more = re.match(rf"(?:the\s+|its\s+)?(?:[\w-]+\s+){{0,2}}?(?:{_MORE_NOUN})\b", rest, re.I)
        own = re.match(rf"(?:the\s+)?(?:{names}|its)\b" if names else r"its\b", rest, re.I)
        if m.group("up"):
            if less:
                return False, less.group(0)
            if more or own:
                return True, m.group("up")
        elif more and not less or own and not less:
            return False, m.group("down")
    return None


# a sentence end, with any citation numbers stuck to it: 'of cases.6,7 The'
_END = re.compile(r"[;\n]+|(?<!e\.g)(?<!i\.e)(?<!et al)(?<!vs)[.!?]+(?:\d+(?:[,\u2013-]\s?\d+)*)?(?=\s|$)")


def _sentences(text: str) -> List[str]:
    parts = [p.strip() for p in _END.split(text)]
    parts = parts[:1] + [re.sub(r"^\d+(?:[,\u2013-]\d+)*\s+(?=[A-Z])", "", p) for p in parts[1:]]   # 'BC. 5 Hormone'
    return [p for p in parts if p]


def _plain(text: str, known) -> Tuple[List[Rule], List[Dict[str, str]]]:
    """Rules from every sentence that states one, and the sentences that gave none, with the reason."""
    rules: List[Rule] = []
    skipped: List[Dict[str, str]] = []
    for s in _sentences(text):
        try:
            rules += rules_from_text(s, known=known)
        except CNLError as e:
            reason = str(e).split("': ", 1)[-1] if has_connective(s) else "states no rule"
            skipped.append({"text": s, "reason": reason})
    return rules, skipped


def _why_none(text: str, skipped: List[Dict[str, str]]) -> str:
    """Message for a text that gave no plain rule, saying whether the literature reader would help."""
    tried = [k for k in skipped if k["reason"] != "states no rule"]
    if tried:
        msg = "; ".join(f"'{k['text']}': {k['reason']}" for k in tried)
    else:
        msg = "nothing here is worded as a rule, such as 'if A then B', 'A causes B' or 'B when A'"
    try:
        found = _literature(text)[0]
    except CNLError:
        return msg + ". The literature reader finds no gene acting on another either"
    if not found:
        return msg + ". The literature reader finds linked genes, but no direction or sign"
    return msg + f". The literature reader finds {len(found)} possible rule{'s' if len(found) > 1 else ''}: set 'Read as' to literature"


# 'B, a phosphatase that inactivates C, is phosphorylated by A' says two things about B
_ASIDE = re.compile(r"\b([A-Z][\w-]*\d*),\s+(?:an?\s[^,.;]{3,160}?\s(?:that|which)|which)\s+(\w+(?:s|ed)\b[^,.;]{3,160}),\s+"
                    r"((?:is|was|has been|can be)\s+[^.;]+)")


def _inner(m: "re.Match") -> str:
    """'Su(fu)' is one name; in 'p27(Kip1)' the brackets repeat it."""
    before = re.search(r"\w+$", m.string[:m.start()]).group(0)
    from .names import key, load
    whole = key(before + m.group(1))
    return m.group(1) if whole in load()["symbols"] or whole in _COMMON_KEY else ""


def _pair(m: "re.Match") -> str:
    """'SMAD2/3' names SMAD2 and SMAD3."""
    from .names import key, load
    stem, first, second = m.groups()
    one, two = (load()["symbols"].get(key(stem + x)) for x in (first, second))
    return f"{one}/{two}" if one and two and stem.lower() != "cdk" and m.group(0).lower() not in COMMON else m.group(0)


def _short_forms(text: str, lex) -> str:
    """'... RUNX2 (xyz) ... xyz': the short form a text defines stands for the gene from there on."""
    for m in list(re.finditer(r"\b([A-Z][A-Z0-9]{2,})\s*\(([A-Za-z][\w-]{1,9})\)", text)):
        gene, short = m.groups()
        if lex["exact"].get(gene) != [gene]:
            continue
        text = text.replace(m.group(0), gene, 1)
        if not re.fullmatch(r"[a-z]+", short) or len(short) > 2:
            text = re.sub(rf"(?<![\w-]){re.escape(short)}(?![\w-])", gene, text)
    return text


def _spell(text: str) -> str:
    """Rewrite gene spellings the lexicon misses, and hide words that only look like gene actions."""
    from .lexicon import find, load
    from .literature import normalize
    lex = load()

    def join(m: "re.Match") -> str:
        w, plain = m.group(0), m.group(1) + m.group(2)
        if w in _NOT_HGNC:
            return _NOT_HGNC[w]
        if lex["exact"].get(plain.upper()) == [plain.upper()] and not find(w):
            return plain.upper()                          # Elk-1 is ELK1, though 'Elk1' is also an old alias
        hits = lex["exact"].get(plain) or lex["fold"].get(plain.lower()) or []
        return plain if len(hits) == 1 and not find(w) else w

    text = _STATUS.sub("subtype", normalize(text))
    # a sentence that starts with a small letter ('... ERK [52]. cAMP signaling ...') is still a new sentence
    text = re.sub(r"((?:[a-z]{4}|\d\)|[\])])\.\s+)(?=[a-z][\w/-]*\s)(?!(?:et|al|and|or|of)\b)", r"\1The ", text)
    text = re.sub(r"\s*\|\s*(?=[A-Z])", " ", text)                          # quotes joined by '|'
    text = re.sub(r"(?<=\w)\((?=\w{1,5}\))(\w+)\)", _inner, text)        # p27(Kip1), Su(fu)
    text = re.sub(r"(?<=\w)_(?=[\s.,;:)/-]|$)", "", text)                  # 'HIF-1_': a Greek letter was lost
    text = re.sub(r"\b(CDK[12])\)?-(?=cyclin [ABE])|\b(cyclin [ABE]\d?)-(?=CDK[12]\b)", lambda m: (m.group(1) or m.group(2)) + " and ", text, flags=re.I)
    text = re.sub(r"(?<![\w-])([A-Za-z]+-?)(\d)/-?(\d)(?![\w/])", _pair, text)
    text = _COMMON_RE.sub(lambda m: _COMMON_KEY[re.sub(r"[- ]", "", m.group(1).lower())], text)
    text = _SUFFIX.sub(" -", text)
    text = rewrite(text, [(a, b) for _, a, b, _ in find(text)])
    text = _short_forms(text, lex)
    text = re.sub(r"\bby ([A-Za-z][\w-]*)/([A-Za-z][\w-]*)(?![\w/])", r"by \1 and \2", text)           # 'by cyclin A/CDK2'
    # taking a phosphate off is the opposite of putting it on; if the text says what it does, that decides
    text = re.sub(rf"\bdephosphorylat(?:es|ed|ing|e)\s*(?:,|and|,\s*and)\s+(?:thereby\s+|thus\s+)?(?=(?:re)?activat|stabili)", "", text, flags=re.I)
    # 'decreased the stability and transcriptional activity of B', 'transcriptionally represses B': not the verb
    text = re.sub(r"\btranscriptionally\s+", "", text, flags=re.I)
    text = re.sub(r"\b(?<!post-)transcriptional(?=\s+\w)", "gene", text, flags=re.I)
    text = re.sub(r"\baccelerat(?=e|i)", "enhanc", text, flags=re.I)
    text = re.sub(r"\bpositively\s+regulat(?=e|i)", "activat", text, flags=re.I)
    text = re.sub(r"\bnegatively\s+regulat(?=e|i)", "inhibit", text, flags=re.I)
    text = re.sub(r"\b(?:acts?|functions?|serves?|acted|functioned|is|was)\s+as\s+an?\s+(?:\w+\s+)?positive\s+regulator\s+of\b", "activates", text, flags=re.I)
    text = re.sub(r"\b(?:acts?|functions?|serves?|acted|functioned|is|was)\s+as\s+an?\s+(?:\w+\s+)?negative\s+regulator\s+of\b", "inhibits", text, flags=re.I)
    text = re.sub(r"ing,?\s+and\s+(?:therefore|thereby|thus|consequently|hence)\s+(\w+ing),", r"ing and \1", text)
    text = _ASIDE.sub(r"\1 \3; \1 \2", text)
    text = re.sub(r"\b(?:dephosphorylat|deactivat)(?=e|i)", "inactivat", text, flags=re.I)
    text = _SENSITIVE.sub(r"\1stimuli", text)
    text = re.sub(r"\b(?:enhancer|promoter)(s?)\b", r"element\1", text, flags=re.I)     # not 'enhances', 'promotes'
    text = _LESS_A.sub(lambda m: f"{m.group(1)}loss of {m.group(2) or m.group(3)}", text)
    text = _HIGHER.sub(r"\1 increased", text)
    text = _LOSS_THEN.sub(r"\1", text)
    if _IR_YES.search(text) and not _IR_NO.search(text):
        text = re.sub(r"(?<![\w-])IR(?![\w-])", "INSR", text)
    return _HYPHEN.sub(join, text)


# 'A and B together activate C' needs both genes: one rule 'A & B -> C', not 'A -> C' and 'B -> C', which mean A or B.
# These patterns read a sentence in which each gene name is replaced by its number between two \x01 marks.
_G = r"\x01\d+\x01"
_ONE = rf"(?:the\s+)?{_G}"
_SEP = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
_MANY = rf"{_ONE}(?:{_SEP}{_ONE})+"
_LISTED = rf"{_ONE}(?:{_SEP}{_ONE})*"
_PARTNER = re.compile(rf"({_G})\s*,?\s+together\s+with\s+({_ONE}(?:(?:(?:\s*,\s*{_ONE})+\s*,?)?\s+and\s+{_ONE})?)")
# lower case only, and next to the genes: 'Together, these results show that A and B activate C' says nothing about both
_BOTH_NEEDED = (
    re.compile(rf"(?P<genes>{_MANY})\s*,?\s+(?:(?:act|work|function)(?:s|ed|ing)?\s+)?(?P<cue>together)\b(?!\s+(?:with|these|this|those|our)\b)"),
    re.compile(rf"\b[Bb]oth\s+(?P<genes>{_MANY})\s+(?:are|were)\s+(?P<cue>required|needed|necessary)\b"),
    re.compile(rf"(?P<genes>{_MANY})\s+(?:are|were)\s+both\s+(?P<cue>required|needed|necessary)\b"))


def _marked(s: str, nodes) -> Tuple[str, List[Tuple[str, str]]]:
    """`s` with its gene names replaced by numbers, and the (gene, name as written) behind each number."""
    from .literature import mentions
    found = [(x, y, n.id) for n in nodes for x, y in mentions(s, n)]
    found.sort(key=lambda m: (m[0] - m[1], s[m[0]:m[1]].lower() != m[2].lower(), m[0]))      # the longest name first
    spans: List[Tuple[int, int, str]] = []
    for x, y, gene in found:
        if all(y <= u or v <= x for u, v, _ in spans):
            spans.append((x, y, gene))
    out, genes, at = "", [], 0
    for x, y, gene in sorted(spans):
        out += f"{s[at:x]}\x01{len(genes)}\x01"
        genes.append((gene, s[x:y]))
        at = y
    return out + s[at:], genes


def _after_loss(before: str) -> bool:
    """'loss of A and B together' is about losing them, not about both acting."""
    from .literature import PERTURB
    return re.search(rf"\b(?:{PERTURB}|absence|lack)\s+of\s+(?:(?:both|the)\s+)*$", before, re.I) is not None


def _side_by_side(text: str, nodes) -> str:
    """'A together with B' -> 'A and B together', so that the reader takes both genes as acting."""
    marked, genes = _marked(text, nodes)
    marked = _PARTNER.sub(lambda m: m.group(0) if _after_loss(m.string[:m.start()]) else f"{m.group(1)} and {m.group(2)} together", marked)
    return re.sub(r"\x01(\d+)\x01", lambda m: genes[int(m.group(1))][1], marked)


def _needed_together(s: str, nodes) -> List[Tuple[Set[str], Set[str], str]]:
    """(genes that are all needed, genes they act on, the word that says so) for each such statement in a sentence."""
    marked, genes = _marked(s, nodes)
    ids = lambda part: {genes[int(k)][0] for k in re.findall(r"\x01(\d+)\x01", part)}
    out = []
    for pattern in _BOTH_NEEDED:
        for m in pattern.finditer(marked):
            before, after = marked[:m.start()], marked[m.end():]
            if _after_loss(before):
                continue
            targets: Set[str] = set()
            t = re.match(rf"[^\x01]*({_LISTED})", after)                                          # '... together activate C'
            if t:
                targets |= ids(t.group(1))
            t = re.search(rf"({_LISTED})[^\x01]*\bby\s+(?:(?:both|the)\s+)*$", before)              # 'C is activated by ... together'
            if t:
                targets |= ids(t.group(1))
            out.append((ids(m.group("genes")), targets, m.group("cue")))
    return out


def _joint(links, nodes) -> Dict[Tuple[str, str, str], Tuple[List[str], str]]:
    """(sentence, A, B) -> (all genes needed for B, the word that says so), for the links that make one AND rule.
    Only if the reader found that every one of the genes activates B. Joint inhibition needs no AND rule:
    '~A -> C' and '~B -> C' already say that C is off only when A and B are both on."""
    out: Dict[Tuple[str, str, str], Tuple[List[str], str]] = {}
    for s in dict.fromkeys(it.sentence for it, _ in links):
        for group, targets, cue in _needed_together(s, nodes):
            for b in targets - group:
                here = [it for it, bare in links if it.sentence == s and it.b == b and it.a in group and not bare]
                if len(group) > 1 and {it.a for it in here} == group and all(it.effect in ("activates", "increases") for it in here):
                    for a in group:
                        out.setdefault((s, a, b), (sorted(group), cue))
    return out


def _literature(text: str) -> Tuple[List[Rule], List[str]]:
    from .lexicon import nodes_for
    from .literature import as_rule, atom, extract, mentions
    text = _spell(text)
    nodes = nodes_for(text)
    text = _side_by_side(text, nodes)
    rules, notes, links = [], [], []
    for it in extract(text, nodes):
        if _NOUN.fullmatch(it.trigger) and not _ACTS.search(it.sentence):
            continue
        way = _by_way_of(it.sentence, nodes)
        if any((it.b, it.a) == (c, b) for c, b, _ in way):
            up = next(up for c, b, up in way if (it.b, it.a) == (c, b))
            it.a, it.b, it.effect, it.trigger = it.b, it.a, "activates" if up else "inhibits", "through " + it.trigger
            links.append((it, False))
            continue
        spans = [sp for n in nodes if n.id == it.b for sp in mentions(it.sentence, n)]
        if spans and all(re.match(rf" -(?:{_AGENT})\b", it.sentence[y:]) and not (
                it.sentence[y:].startswith(" -dependent") and re.search(r"(?:ing|[^s]s)\s+$", it.sentence[:x])) for x, y in spans):
            continue                                      # 'CD40-stimulated cells': CD40 acts, nothing acts on it;
                                                          # but 'driving ERK-dependent programs' does act on ERK
        if spans and all(_TOOL.match(it.sentence[y:]) for x, y in spans):
            continue                                      # 'with MEK inhibitors': a tool of the experiment
        if spans and all(_WITHOUT.search(it.sentence[:x]) for x, y in spans) and it.effect in _FLIP:
            it.a, it.b, it.effect = it.b, it.a, _FLIP[it.effect]                 # 'B is reduced in the absence of A'
            links.append((it, False))
            continue
        firsts = [p for n in nodes if n.id == it.a for p, _ in mentions(it.sentence, n)]
        if spans and firsts and spans[-1][1] <= min(firsts) and all(_OF_KIND.search(it.sentence[:x]) for x, y in spans):
            continue                                      # 'C, an effector of B, is activated by A': A acts on C
        if _other_subject(it, nodes):
            continue
        told = _between(it, nodes) if it.effect != "links" else None
        bare = False                                      # only 'phosphorylates', with no word on the outcome
        if told is not None:
            it.effect = "activates" if told else "inhibits"
        elif _WEAK_TRIGGER.match(it.trigger):
            then = _consequence(it, nodes)
            if not then and re.match("phosphorylat", it.trigger, re.I):
                then = _stated(it, nodes) or _afterwards(text, it, nodes)
                bare = not then
            if then:
                it.effect, it.trigger = ("activates" if then[0] else "inhibits"), f"{it.trigger} ... {then[1]}"
        links.append((it, bare))
    joint = _joint(links, nodes)
    for it, bare in links:
        if bare and any(o.a == it.a and o.b == it.b and not b and o.effect in _FLIP for o, b in links):
            continue                                      # another sentence says what the phosphorylation does
        if not bare and (it.sentence, it.a, it.b) in joint:
            group, cue = joint[(it.sentence, it.a, it.b)]
            rule = Rule(frozenset(Literal(atom(g)) for g in group), atom(it.b))
            if rule not in rules:                         # one rule for the group, not one for each gene
                rules.append(rule)
                notes.append(f"{' and '.join(group)} \u2192 {it.b} (from '{cue}': all of them are needed)")
            continue
        if bare:
            it.effect = "regulates"                       # phosphorylation can switch B on or off: no sign, no rule
        arrow, rule = as_rule(it)
        if rule:
            if parse_rule(rule) not in rules:             # two sentences can state the same link
                rules.append(parse_rule(rule))
            notes.append(f"{arrow} (from '{it.trigger}')")
        else:
            notes.append(f"{arrow} (from '{it.trigger}'): no rule, " + (
                "the text does not say whether the phosphorylation activates or inhibits" if bare else "the link has no direction or sign"))
    if not notes:
        named = ", ".join(n.id for n in nodes)
        raise CNLError("the text does not say that one gene acts on another"
                       + (f" (genes named: {named})" if named else " (no genes named)"))
    return rules, notes


def _add(session: Session, rule: Rule) -> Dict[str, str]:
    rule = session._rule(rule)
    out = {"rule": str(rule), "words": say_rule(rule), "status": "new", "note": ""}
    if any(l.atom == rule.head for l in rule.body):
        return {**out, "status": "left out", "note": f"'{rule.head}' is both a condition and the conclusion"}
    msg = session._add_rule(rule)
    if msg.startswith("Already known"):
        out["status"] = "duplicate"
    elif msg.startswith("Rejected"):
        out.update(status="left out", note=msg.split(": ", 1)[1])
    return out


def read_one(text: str, mode: str = "plain", session: Optional[Session] = None) -> Dict[str, Any]:
    """One rule text -> {text, mode, status, message, notes, skipped, rules}.
    A passage is read sentence by sentence; `skipped` lists the sentences that gave no rule.
    Never raises on bad text.
    status: 'read' (at least one rule), 'no rule' (nothing to turn into a rule), 'error' (a bug)."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    session = Session() if session is None else session
    text = text.strip()
    body, m = text, _PREFIX.match(text)
    if m:
        mode, body = ("plain" if m.group(1).lower() == "rule" else "literature"), text[m.end():]
    row: Dict[str, Any] = {"text": text, "mode": mode, "status": "read", "message": "", "notes": [],
                           "skipped": [], "rules": []}
    try:
        if "->" in body:
            rules = [parse_cnl_rule(body)]
        elif mode == "literature":
            rules, row["notes"] = _literature(body)
        else:
            rules, row["skipped"] = _plain(body, session.names.values())
            if not rules and row["skipped"]:
                raise CNLError(_why_none(body, row["skipped"]))
        row["rules"] = [_add(session, r) for r in rules]
        if not rules:
            row["status"] = "no rule"
            row["message"] = "; ".join(row["notes"]) or "the text is empty"
    except CNLError as e:
        row.update(status="no rule", message=str(e))
    except Exception as e:  # noqa: BLE001  - reported on its own row; the rest go on
        row.update(status="error", message=f"{type(e).__name__}: {e}")
    return row


def read_texts(texts: Iterable[str], mode: str = "plain") -> Iterator[Dict[str, Any]]:
    """Yield one result per text, in order, as each is finished."""
    session = Session()
    for n, text in enumerate(texts, 1):
        yield {"n": n, **read_one(text, mode, session)}
