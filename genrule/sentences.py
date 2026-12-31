# SPDX-License-Identifier: MIT
"""Plain English -> rules. Deterministic; no language model.

Reads everyday sentences and writes the Horn rules they state. One sentence can give
several rules, and a paragraph is read sentence by sentence.

    If it rains, the grass is wet.                 it_rains -> grass_wet
    The grass is wet when it rains.                (same)
    Fever or high CRP leads to inflammation.       fever -> inflammation ; CRP_high -> inflammation
    Wet grass makes the ground slippery.           grass_wet -> ground_slippery   (if grass_wet is known)
    Smoking causes cough and fatigue.              smoking -> cough ; smoking -> fatigue
    Both fever and cough indicate flu unless the patient is vaccinated.
                                                   cough & fever & ~patient_vaccinated -> flu
    Every mammal is warm-blooded.                  mammal -> warm_blooded
    The alarm sounds only if there is smoke.       alarm_sounds -> smoke
    No fever means no infection.                   (rejected: a conclusion cannot be negative)

Connectives, longest match first:
    if A then C | if A, C | when/whenever/once A, C | C if/when/whenever/once A
    A causes/leads to/results in/implies/means/indicates/suggests/triggers/makes/gives C
    C because (of) A | A, so/therefore/hence C | every/all/any A is/are C | C only if A
Inside A:  or / either...or  -> one rule per alternative;  and / , / both...and -> all needed;
    unless X / except when X -> adds 'not X';  not X / no X / without X -> negated condition.
Inside C:  and -> one rule per conclusion; 'or' is refused (a Horn rule has one conclusion).
Literals:  'X is Y' -> X_Y ;  'high X' / 'low X' / 'elevated X' ... -> X_high / X_low / X_elevated ;
    any other phrase -> words joined by _ (articles dropped). Same as the chat's fact syntax.
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .cnl import CNLError, match_key, parse_literal
from .rules import Literal, Rule

# adjectives that come before the noun in English but after it in atom names: 'high CRP' -> CRP_high
_PRE_ADJ = {"high", "low", "elevated", "raised", "increased", "decreased", "reduced", "normal",
            "abnormal", "positive", "negative", "severe", "mild", "acute", "chronic", "present", "absent"}
_FILLER = re.compile(r"^(?:there\s+is|there\s+are|we\s+have|you\s+have)\s+", re.I)
_NEG_PREFIX = re.compile(r"^(?:not|no|without|never)\s+", re.I)

_CAUSAL = (r"leads?\s+to|results?\s+in|causes?|implies|imply|means|mean|indicates?|suggests?|"
           r"triggers?|makes?|gives?|produces?|is\s+a\s+sign\s+of|are\s+signs\s+of|points?\s+to")


def _literal(phrase: str) -> Literal:
    t = phrase.strip().strip(",").strip()
    t = _FILLER.sub("", t)
    neg = False
    m = _NEG_PREFIX.match(t)
    if m:
        neg, t = True, t[m.end():]
    words = t.split()
    while words and words[0].lower() in ("the", "a", "an"):
        words = words[1:]
    if not words:
        raise CNLError(f"empty condition in '{phrase}'")
    # 'high CRP' -> 'CRP is high'   (only when there is no verb already)
    low = [w.lower() for w in words]
    if len(words) >= 2 and low[0] in _PRE_ADJ and "is" not in low and "are" not in low:
        t = " ".join(words[1:]) + " is " + words[0].lower()
    lit = parse_literal(t)
    return Literal(lit.atom, lit.positive != neg)


def _split_list(text: str, word: str) -> List[str]:
    parts = re.split(rf"\s*,\s*(?:{word}\s+)?|\s+{word}\s+", text.strip(), flags=re.I)
    return [p for p in (p.strip() for p in parts) if p]


def _conditions(text: str) -> List[List[Literal]]:
    """Condition phrase -> alternatives (DNF): [[lits of alt 1], [lits of alt 2], ...]."""
    text = text.strip()
    unless: List[Literal] = []
    m = re.search(r"\s*,?\s+(?:unless|except\s+when|except\s+if)\s+(.+)$", text, re.I)
    if m:
        for part in _split_list(m.group(1), "and"):
            l = _literal(part)
            unless.append(Literal(l.atom, not l.positive))
        text = text[:m.start()]
    text = re.sub(r"^(?:either|both)\s+", "", text, flags=re.I)
    alts = []
    for alt in re.split(r"\s+or\s+", text, flags=re.I):
        alt = re.sub(r"^(?:either|both)\s+", "", alt.strip(), flags=re.I)
        alt = re.sub(r"\s+together\s+with\s+|\s+as\s+well\s+as\s+", " and ", alt, flags=re.I)
        alt = re.sub(r"\s+(?:without|but\s+not|and\s+no)\s+", " and not ", alt, flags=re.I)
        parts = _split_list(alt, "and")
        alts.append([_literal(p) for p in parts] + unless)
    return alts


def _conclusions(text: str) -> List[Literal]:
    text = re.sub(r"^(?:then|so|therefore|hence)\s+", "", text.strip(), flags=re.I)
    if re.search(r"\s+or\s+", text, re.I):
        raise CNLError("a conclusion with 'or' cannot be a rule (each rule has one definite conclusion)")
    m = re.search(r"\s*,?\s+(?:unless|except\s+when|except\s+if)\s+(.+)$", text, re.I)
    if m:
        raise CNLError("put 'unless ...' with the conditions, e.g. 'if A unless B then C'")
    out = [_literal(p) for p in _split_list(re.sub(r"^both\s+", "", text, flags=re.I), "and")]
    for l in out:
        if not l.positive:
            raise CNLError(f"a conclusion cannot be negative ('{l}'); state what does follow instead")
    return out


def _split_sentence(s: str) -> Optional[Tuple[str, str]]:
    """Return (conditions, conclusions) text for one sentence, or None if no connective is found."""
    t = s.strip()
    pats = [
        (r"^if\s+(?P<a>.+?)\s*,?\s+then\s+(?P<c>.+)$", None),
        (r"^(?:when|whenever|once)\s+(?P<a>.+?)\s*,?\s+then\s+(?P<c>.+)$", None),
        (r"^(?:if|when|whenever|once|given)\s+(?P<a>.+),\s*(?P<c>[^,]+)$", None),
        (r"^(?:every|all|any|each)\s+(?P<a>.+?)\s+(?:is|are)\s+(?P<c>.+)$", None),
        (r"^(?P<c>.+?)\s+only\s+if\s+(?P<a>.+)$", "only_if"),
        (r"^(?P<c>.+?)\s*,?\s+(?:if|when|whenever|once)\s+(?P<a>.+)$", None),
        (r"^(?P<c>.+?)\s*,?\s+because(?:\s+of)?\s+(?P<a>.+)$", None),
        (r"^(?P<a>.+?)\s*,?\s+(?:so|therefore|hence|thus)\s+(?P<c>.+)$", None),
        (rf"^(?P<a>.+?)\s+(?:{_CAUSAL})\s+(?P<c>.+)$", None),
    ]
    for p, kind in pats:
        m = re.match(p, t, re.I | re.S)
        if m:
            a, c = m.group("a"), m.group("c")
            if kind == "only_if":       # 'C only if A' says C needs A: C -> A
                a, c = c, a
            return a, c
    return None


def sentences(text: str) -> List[str]:
    return [s for s in (x.strip() for x in re.split(r"[.;!\n]+", text)) if s]


def has_connective(text: str) -> bool:
    return any(_split_sentence(s) for s in sentences(text))


def _reorder(rule: Rule, seen: dict) -> Rule:
    """'wet grass' and 'grass is wet' are one atom: a two-word atom whose reverse is already
    known takes the known name. `seen` maps match keys to names and grows as atoms appear."""
    def fix(a: str) -> str:
        k = match_key(a)
        if k not in seen:
            w = a.split("_")
            rk = match_key(f"{w[1]}_{w[0]}") if len(w) == 2 else None
            seen[k] = seen.get(rk, a) if rk else a
        return seen[k]
    return Rule(frozenset(Literal(fix(l.atom), l.positive) for l in rule.body), fix(rule.head))


def rules_from_text(text: str, known=()) -> List[Rule]:
    """All rules stated by a sentence or paragraph. Raises CNLError naming the sentence it cannot read.
    `known` atoms (e.g. a chat session's) let 'wet grass' match an existing 'grass_wet'."""
    out: List[Rule] = []
    seen = {match_key(a): a for a in known}
    for s in sentences(text):
        w = s.split(" ", 1)
        if w[0][:1].isupper() and w[0][1:].islower():          # sentence-initial capital: 'Fever' -> 'fever'
            s = " ".join([w[0].lower()] + w[1:])
        # a trailing 'unless ...' qualifies the whole sentence: 'A causes C unless B'
        parts = None
        m = re.search(r"\s*,?\s+(?:unless|except\s+when|except\s+if)\s+(.+)$", s, re.I)
        if m:
            parts = _split_sentence(s[:m.start()])
            if parts is not None:
                parts = (parts[0] + m.group(0), parts[1])
        if parts is None:
            parts = _split_sentence(s)
        if parts is None:
            raise CNLError(f"no rule found in '{s}' (try 'if ... then ...', '... causes ...', '... when ...')")
        try:
            alts, heads = _conditions(parts[0]), _conclusions(parts[1])
            for body in alts:
                for h in heads:
                    if any(l.atom == h.atom for l in body):
                        raise CNLError(f"'{h.atom}' is both a condition and the conclusion")
                    if len({l.atom for l in body}) < len(body):
                        raise CNLError("the same thing appears twice among the conditions")
                    r = _reorder(Rule(frozenset(body), h.atom), seen)
                    if r not in out:
                        out.append(r)
        except CNLError as e:
            raise CNLError(f"in '{s}': {e}") from None
    return out
