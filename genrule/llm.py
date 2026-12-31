# SPDX-License-Identifier: MIT
"""Phase 1: an LLM proposes the next rule, constrained by the rule grammar.

The grammar is enforced twice:
  1. at decoding time, through a JSON schema whose atom field is an enum of the
     dataset's input atoms (Claude structured outputs), so the model cannot name
     an atom that does not exist or put anything but the target in the head;
  2. after decoding, by `validate`, which also checks what a schema cannot say
     cleanly (body length, repeated atoms, rules already accepted or rejected).
     An invalid proposal is sent back with the reason, up to `max_retries` times.

The backend is pluggable. `ClaudeBackend` calls the Claude API (needs the
`anthropic` package and credentials); `ScriptedBackend` replays fixed answers
so the loop can be tested offline. The rest of the package stays stdlib-only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence

from .generators import Context, Proposal
from .rules import STOP, Literal, Rule


class LLMError(RuntimeError):
    pass


# ---------------------------------------------------------------- grammar

def rule_schema(atoms: Sequence[str], allow_negation: bool = True) -> Dict[str, Any]:
    """JSON schema for one proposal: either a rule body for the target, or stop."""
    lit_props: Dict[str, Any] = {"atom": {"type": "string", "enum": sorted(atoms)}}
    if allow_negation:
        lit_props["negated"] = {"type": "boolean"}
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["rule", "stop"]},
            "body": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": lit_props,
                    "required": sorted(lit_props),
                    "additionalProperties": False,
                },
            },
            "rationale": {"type": "string"},
        },
        "required": ["action", "body", "rationale"],
        "additionalProperties": False,
    }


def validate(obj: Mapping[str, Any], ctx: Context, max_body: int, allow_negation: bool) -> Proposal:
    """Turn a decoded proposal into a Rule or STOP, or raise ValueError with a reason the model can act on."""
    if obj.get("action") == "stop":
        return STOP
    if obj.get("action") != "rule":
        raise ValueError("action must be 'rule' or 'stop'")
    body = obj.get("body") or []
    if not body:
        raise ValueError("a rule needs at least one condition")
    if len(body) > max_body:
        raise ValueError(f"at most {max_body} conditions are allowed, got {len(body)}")
    atoms = set(ctx.data.atoms)
    lits = []
    for item in body:
        a = item.get("atom")
        if a not in atoms:
            raise ValueError(f"'{a}' is not an input atom")
        neg = bool(item.get("negated", False))
        if neg and not allow_negation:
            raise ValueError("negated conditions are not allowed in this run")
        lits.append(Literal(a, not neg))
    if len({l.atom for l in lits}) < len(lits):
        raise ValueError("the same atom appears twice in the body")
    rule = Rule(frozenset(lits), ctx.data.target)
    if rule in ctx.rules:
        raise ValueError(f"{rule} is already accepted")
    if rule in ctx.rejected:
        why = ctx.rejection_reasons.get(rule, "rejected")
        raise ValueError(f"{rule} was already rejected ({why})")
    return rule


# ---------------------------------------------------------------- prompt

SYSTEM = """You induce propositional Horn rules from data, one rule per turn.
A rule has the form  c1 & c2 & ... -> TARGET , where each condition is an input atom
(or, when allowed, a negated input atom, read as negation-as-failure). An example is
predicted positive when any accepted rule fires on it.

Each turn you see the accepted rules so far, the rules a verifier rejected and why, and
the examples the current rules get wrong. Propose the single next rule that best covers
the remaining false negatives while firing on as few negative examples as possible.
Prefer short rules. Use the atom descriptions, when given, as prior knowledge about
which conditions are plausible. Answer with action "stop" when no further rule would
help. Keep the rationale to one sentence."""


def _fmt_example(facts, atoms_order) -> str:
    on = [a for a in atoms_order if a in facts]
    return "{" + ", ".join(on) + "}"


def build_prompt(ctx: Context, max_body: int, allow_negation: bool,
                 descriptions: Optional[Mapping[str, str]] = None, max_examples: int = 8) -> str:
    d = ctx.data
    atoms = list(d.atoms)
    neg = [e for e in d.examples if not e.label]
    fn = ctx.false_negatives
    lines = [f"Target: {d.target}",
             f"Data: {len(d.examples)} examples, {d.positives} positive.",
             f"Body length: 1 to {max_body} conditions. Negation: {'allowed' if allow_negation else 'not allowed'}.",
             ""]
    lines.append("Input atoms (share true among uncovered positives | among negatives):")
    for a in atoms:
        p_fn = sum(a in e.facts for e in fn) / len(fn) if fn else 0.0
        p_ng = sum(a in e.facts for e in neg) / len(neg) if neg else 0.0
        desc = f" - {descriptions[a]}" if descriptions and a in descriptions else ""
        lines.append(f"  {a}: {p_fn:.2f} | {p_ng:.2f}{desc}")
    lines.append("")
    lines.append("Accepted rules:" if ctx.rules else "Accepted rules: none yet")
    lines += [f"  {r}" for r in ctx.rules]
    if ctx.rejected:
        lines.append("Rejected rules (do not propose again):")
        for r in sorted(ctx.rejected, key=str):
            lines.append(f"  {r}   [{ctx.rejection_reasons.get(r, 'rejected')}]")
    lines.append("")
    lines.append(f"Uncovered positives (false negatives): {len(fn)}")
    lines += ["  " + _fmt_example(e.facts, atoms) for e in fn[:max_examples]]
    lines.append(f"Wrongly derived negatives (false positives): {len(ctx.false_positives)}")
    lines += ["  " + _fmt_example(e.facts, atoms) for e in ctx.false_positives[:max_examples]]
    lines.append("")
    lines.append("Propose the next rule, or stop.")
    return "\n".join(lines)


# ---------------------------------------------------------------- backends

class Backend(Protocol):
    def complete(self, system: str, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]: ...


@dataclass
class ScriptedBackend:
    """Replays fixed answers (dicts) in order; after the script runs out it answers stop."""
    answers: List[Dict[str, Any]]
    prompts: List[str] = field(default_factory=list)

    def complete(self, system, prompt, schema):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else {"action": "stop", "body": [], "rationale": ""}


@dataclass
class ClaudeBackend:
    """Claude via the Anthropic SDK, with structured outputs carrying the rule grammar.

    Credentials: `ant auth login`, or set ANTHROPIC_API_KEY.
    `fallbacks=True` lets the API re-run a request on another model if a safety
    classifier declines it (server-side fallback beta); set False to turn it off.
    """
    model: str = "claude-opus-5-5"
    effort: str = "medium"          # low | medium | high | xhigh | max
    max_tokens: int = 16000
    fallbacks: bool = True
    client: Any = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.client is None:
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("The Claude backend needs the SDK: pip install anthropic") from e
            self.client = anthropic.Anthropic()

    def complete(self, system, prompt, schema):
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if self.fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        self.calls += 1
        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            raise LLMError("the model declined the request")
        if resp.stop_reason == "max_tokens":
            raise LLMError("the answer was cut off at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            raise LLMError("no text in the response")
        return json.loads(text)


# ---------------------------------------------------------------- generator

@dataclass
class ProposalLog:
    step: int
    attempt: int
    answer: Dict[str, Any]
    error: Optional[str]


@dataclass
class LLMGenerator:
    """Generator that asks an LLM for p(r_t | D, F_t, R_<t), constrained by the rule grammar."""
    backend: Backend
    max_body: int = 2
    allow_negation: bool = True
    descriptions: Optional[Dict[str, str]] = None   # atom -> plain-language meaning (prior knowledge)
    max_retries: int = 3
    max_examples: int = 8
    log: List[ProposalLog] = field(default_factory=list)

    @property
    def invalid_rate(self) -> float:
        """Share of decoded answers the grammar check refused (lower = the schema did more of the work)."""
        return sum(l.error is not None for l in self.log) / len(self.log) if self.log else 0.0

    def propose(self, ctx: Context) -> Proposal:
        if not ctx.false_negatives:
            return STOP
        schema = rule_schema(ctx.data.atoms, self.allow_negation)
        prompt = build_prompt(ctx, self.max_body, self.allow_negation, self.descriptions, self.max_examples)
        feedback: List[str] = []
        for attempt in range(self.max_retries + 1):
            full = prompt if not feedback else prompt + "\n\nYour earlier answers were invalid:\n" + "\n".join(feedback)
            answer = self.backend.complete(SYSTEM, full, schema)
            try:
                out = validate(answer, ctx, self.max_body, self.allow_negation)
            except ValueError as e:
                self.log.append(ProposalLog(ctx.step, attempt, answer, str(e)))
                feedback.append(f"  - {e}")
                continue
            self.log.append(ProposalLog(ctx.step, attempt, answer, None))
            return out
        return STOP
