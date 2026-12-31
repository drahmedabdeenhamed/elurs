# SPDX-License-Identifier: MIT
"""Sentence -> signed arrow, with an interchangeable translator.

A translator answers one question about one passage and two named nodes A and B: does the passage
state that A affects B, and with which sign? The language model reads only the passage; the pattern
reader (genrule.literature) is the version without a language model.

    make("pattern")                       hand-written patterns, no model
    make("ollama:gemma2:9b")              an open-weight model served locally by Ollama
    make("ollama:qwen3:8b:think")         the same weights with thinking on; ":nothink" switches it off
    make("claude-cli:claude-opus-5-5:low")   Claude through the `claude` command (its own sign-in)
    make("claude-api:claude-opus-5-5:high")  Claude through the Anthropic SDK (genrule.llm)

The last part of a Claude name is the effort level: low against high is the plain-against-reasoning
comparison (this model cannot switch thinking off).
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .literature import judge, node_from_label

SYSTEM = """You read one passage from a scientific paper and report what it states about two named nodes, A and B.

Answer from the passage alone. Do not use what you know about these molecules from elsewhere: if the passage does not state the effect, the answer is "no", even when you know the effect is real.

link: "yes" if the passage states that A affects B (directly, or through steps the passage itself describes), otherwise "no". Being listed together, being correlated, or B affecting A is "no".
effect: "activates" if, according to the passage, more A means more or more active B; "inhibits" if more A means less or less active B; "unclear" if there is a link but its direction is not stated; "none" if link is "no". Reason from the perturbation: if losing or blocking A raises B, A inhibits B.
amount: "increases" or "decreases" only if the passage says that the amount of B (its expression, level, production or degradation) changes; otherwise "not stated".
quote: the shortest run of words copied exactly from the passage that supports the answer; empty if link is "no"."""

SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "link": {"type": "string", "enum": ["yes", "no"]},
        "effect": {"type": "string", "enum": ["activates", "inhibits", "unclear", "none"]},
        "amount": {"type": "string", "enum": ["increases", "decreases", "not stated"]},
        "quote": {"type": "string"},
    },
    "required": ["link", "effect", "amount", "quote"],
    "additionalProperties": False,
}


@dataclass
class Arrow:
    link: bool
    sign: Optional[bool]          # True activates, False inhibits, None not stated
    amount: str                   # increases / decreases / not stated
    quote: str = ""
    thought: int = 0              # characters of thinking returned, to check that the switch worked
    error: str = ""               # a failed call: the row is unanswered, never "no"


def prompt(passage: str, a: str, a_means: str, b: str, b_means: str) -> str:
    return f"Passage:\n{passage}\n\nA: {a} ({a_means})\nB: {b} ({b_means})\n\nWhat does the passage state about A's effect on B?"


def to_arrow(d: Dict[str, Any]) -> Arrow:
    for k, spec in SCHEMA["properties"].items():
        if k not in d or ("enum" in spec and d[k] not in spec["enum"]):
            raise ValueError(f"bad answer: {k}={d.get(k)!r}")
    if d["link"] == "no":
        return Arrow(False, None, "not stated")
    return Arrow(True, {"activates": True, "inhibits": False}.get(d["effect"]), d["amount"], d["quote"])


class PatternTranslator:
    name = "pattern"

    def translate(self, passage, a, a_means, b, b_means) -> Arrow:
        j = judge(passage, node_from_label(a, a_means), node_from_label(b, b_means))
        if j.q1 != "Yes":
            return Arrow(False, None, "not stated")
        sign = {"activates": True, "increases": True, "inhibits": False, "decreases": False}.get(j.effect)
        return Arrow(True, sign, j.q2, j.evidence)


class LLMTranslator:
    def __init__(self, name: str, backend) -> None:
        self.name, self.backend = name, backend

    def translate(self, passage, a, a_means, b, b_means) -> Arrow:
        last = ""
        for _ in range(2):
            try:
                arrow = to_arrow(self.backend.complete(SYSTEM, prompt(passage, a, a_means, b, b_means), SCHEMA))
                arrow.thought = getattr(self.backend, "thought", 0)
                return arrow
            except Exception as e:  # noqa: BLE001  - recorded, the row stays unanswered
                last = f"{type(e).__name__}: {e}"[:300]
        return Arrow(False, None, "not stated", error=last)


@dataclass
class OllamaBackend:
    model: str
    url: str = "http://localhost:11434"
    seed: int = 0
    num_ctx: int = 8192
    think: Optional[bool] = None      # None: the model has no thinking switch
    thought: int = 0

    def complete(self, system, prompt, schema):
        body = {"model": self.model, "stream": False, "format": schema,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "options": {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx, "num_predict": 5000 if self.think else 1000}}
        if self.think is not None:
            body["think"] = self.think
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            msg = json.loads(r.read())["message"]
        self.thought = len(msg.get("thinking") or "")
        return json.loads(msg["content"])


@dataclass
class ClaudeCLIBackend:
    """Claude Code's `claude -p`, with no tools, no settings and no saved session."""
    model: str
    effort: str = "low"

    def complete(self, system, prompt, schema):
        cmd = ["claude", "-p", "--model", self.model, "--effort", self.effort, "--system-prompt",
               system + "\n\nReply with one JSON object that follows this schema and nothing else:\n" + json.dumps(schema),
               "--tools", "", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300)
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            raise RuntimeError((p.stderr or p.stdout or "no output").strip()[:200]) from None
        if out.get("is_error"):
            raise RuntimeError(str(out.get("result"))[:200])
        m = re.search(r"\{.*\}", out["result"], re.S)
        if not m:
            raise ValueError("no JSON in the answer")
        return json.loads(m[0])


def make(name: str):
    kind, _, rest = name.partition(":")
    if kind == "pattern":
        return PatternTranslator()
    if kind == "ollama":
        model, _, last = rest.rpartition(":")
        if last in ("think", "nothink"):
            return LLMTranslator(name, OllamaBackend(model, think=last == "think"))
        return LLMTranslator(name, OllamaBackend(rest))
    if kind in ("claude-cli", "claude-api"):
        model, _, effort = rest.partition(":")
        if kind == "claude-cli":
            return LLMTranslator(name, ClaudeCLIBackend(model, effort or "low"))
        from .llm import ClaudeBackend
        return LLMTranslator(name, ClaudeBackend(model=model, effort=effort or "low"))
    raise ValueError(f"unknown translator {name!r}")
