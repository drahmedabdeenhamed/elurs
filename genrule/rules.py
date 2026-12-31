# SPDX-License-Identifier: MIT
"""Rule representation: literals, Horn-style rules, and a tiny text DSL.

DSL:  "a & b & ~c -> h"     (body literals joined by '&', '~' = negation-as-failure)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Iterable


@dataclass(frozen=True, order=True)
class Literal:
    atom: str
    positive: bool = True

    def holds(self, facts: Iterable[str]) -> bool:
        return (self.atom in facts) == self.positive

    def __str__(self) -> str:
        return self.atom if self.positive else f"~{self.atom}"


@dataclass(frozen=True)
class Rule:
    body: FrozenSet[Literal]
    head: str

    def fires(self, facts: Iterable[str]) -> bool:
        facts = set(facts)
        return all(lit.holds(facts) for lit in self.body)

    @property
    def size(self) -> int:
        return len(self.body)

    def __str__(self) -> str:
        body = " & ".join(str(l) for l in sorted(self.body)) or "TRUE"
        return f"{body} -> {self.head}"


class _Stop:
    """End-of-sequence rule, the analogue of <EOS>."""

    def __repr__(self) -> str:
        return "<STOP>"


STOP = _Stop()


def parse_literal(text: str) -> Literal:
    text = text.strip()
    if not text:
        raise ValueError("empty literal")
    if text.startswith("~"):
        return Literal(text[1:].strip(), False)
    return Literal(text, True)


def parse_rule(text: str, allow_self: bool = False) -> Rule:
    """allow_self=True accepts the head in the body, as in Boolean-network update rules
    (the body reads the current state, the head is the next state)."""
    if "->" not in text:
        raise ValueError(f"rule needs '->': {text!r}")
    body_txt, head = (s.strip() for s in text.split("->", 1))
    if not head or head.startswith("~"):
        raise ValueError(f"head must be a positive atom: {text!r}")
    body = frozenset(parse_literal(t) for t in body_txt.split("&")) if body_txt and body_txt.upper() != "TRUE" else frozenset()
    if not allow_self and any(l.atom == head for l in body):
        raise ValueError(f"head appears in body: {text!r}")
    return Rule(body, head)
