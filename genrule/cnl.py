# SPDX-License-Identifier: MIT
"""Controlled English (CNL) -> literals and rules. Deterministic; no language model.

Literal forms (case-insensitive keywords, names kept as written):
    IL6 is high          -> IL6_high
    days are short       -> days_short
    IL6 is not high      -> ~IL6_high
    not IL6_high         -> ~IL6_high
    IL6_high             -> IL6_high
Rule forms:
    if <lit> and <lit> ... then <positive lit>
    <lit> & <lit> -> <atom>            (the engine's own DSL)
"""
from __future__ import annotations

import re
from typing import List

from .rules import Literal, Rule, parse_rule

_NAME = r"[A-Za-z][A-Za-z0-9_\-\.]*"


class CNLError(ValueError):
    pass


_ARTICLES = {"the", "a", "an"}
_WORD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-\.]*$")


def _join(words) -> str:
    kept = [w for w in words if w.lower() not in _ARTICLES]
    if not kept:
        raise CNLError("empty statement")
    for w in kept:
        if not _WORD.match(w):
            raise CNLError(f"cannot use '{w}' in a name (letters, digits, _ - . only)")
    return re.sub(r"[\-\.]+", "_", "_".join(kept))


_PLAIN = {}   # atom -> True if first said as a plain phrase ('wet grass'), False if as 'X is Y'; wording only


def _phrase(words) -> str:
    atom = _join(words)
    if atom not in words:              # a typed name like IL6_high keeps 'is'
        _PLAIN.setdefault(atom, True)
    return atom


def parse_literal(text: str) -> Literal:
    """Read one statement. Any phrase becomes an atom (articles dropped, words joined by _).
    'X is Y' -> X_Y ; 'X is not Y' -> ~X_Y ; 'not X' -> ~X."""
    t = text.strip().rstrip("?.!").strip()
    words = t.split()
    if not words:
        raise CNLError("empty statement")
    low = [w.lower() for w in words]
    if low[0] == "not" or words[0].startswith("~"):
        rest = words[1:] if low[0] == "not" else [words[0][1:]] + words[1:]
        return Literal(_phrase(rest), False)
    verb = next((w for w in low if w in ("is", "are")), None)   # 'days are short' reads like 'days is short'
    if verb:
        i = low.index(verb)
        left, right = words[:i], words[i + 1:]
        neg = bool(right) and right[0].lower() == "not"
        if neg:
            right = right[1:]
        if left and right:
            atom = f"{_join(left)}_{_join(right)}"
            _PLAIN.setdefault(atom, False)
            return Literal(atom, not neg)
    return Literal(_phrase(words), True)


def parse_literals(text: str) -> List[Literal]:
    parts = [p for p in re.split(r"\s*(?:,|\band\b|&)\s*", text.strip(), flags=re.I) if p.strip()]
    if not parts:
        raise CNLError("nothing to read")
    return [parse_literal(p) for p in parts]


def parse_cnl_rule(text: str) -> Rule:
    t = text.strip().rstrip(".")
    if "->" in t:
        try:
            return parse_rule(t)
        except ValueError as e:
            raise CNLError(str(e))
    m = re.fullmatch(r"if\s+(.+?)\s+then\s+(.+)", t, re.I | re.S)
    if not m:
        raise CNLError("a rule reads 'if <conditions> then <conclusion>' or 'a & b -> h'")
    body = parse_literals(m.group(1))
    head = parse_literal(m.group(2))
    if not head.positive:
        raise CNLError("the conclusion must be positive (no 'not' in the 'then' part)")
    if any(l.atom == head.atom for l in body):
        raise CNLError("the conclusion also appears among the conditions")
    if len({l.atom for l in body}) < len(body):
        raise CNLError("the same atom appears twice among the conditions")
    return Rule(frozenset(body), head.atom)


def say(lit: Literal) -> str:
    """Render a literal as readable text: name_value -> 'name is value'; plain phrases and longer atoms -> words."""
    if lit.atom.count("_") == 1 and not _PLAIN.get(lit.atom):
        name, value = lit.atom.split("_")
        return f"{name} is {'' if lit.positive else 'not '}{value}"
    words = lit.atom.replace("_", " ")
    return words if lit.positive else f"not ({words})"


def say_rule(rule: Rule) -> str:
    body = " and ".join(say(l) for l in sorted(rule.body))
    return f"if {body} then {say(Literal(rule.head))}"


def _stem(w: str) -> str:
    """Tiny deterministic stemmer for matching only (never shown): rise/rises/rising -> ris."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def match_key(atom: str) -> str:
    """Atoms with the same key are treated as the same statement."""
    return "_".join(_stem(w) for w in atom.split("_") if w)

