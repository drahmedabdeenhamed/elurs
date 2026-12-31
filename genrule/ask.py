# SPDX-License-Identifier: MIT
"""Questions in plain English, answered by the engine from accepted rules, with the sentences behind them.

    chat = Chat("log/sources.jsonl")
    chat.answer("What happens to ERK if BRAF is lost?", on=["BRAF", "MAP2K1"], model=Claude())

The model is Claude, or an open-weight model that runs in Ollama: Ollama("qwen3:8b").
1. The model turns the question into one command. It sees the question, the earlier questions and the gene names.
2. The engine runs the command on the rules that the judge or a person accepted. No language model takes part.
3. The model words the engine's result. If its words name a gene that is not in the result, the engine's own words are used.
Between 1 and 2, fixed words, not a model, check that the command holds each change that the question names, such as "BRAF is
lost". If one is missing, no answer is given: the person sees a warning and a question to ask instead.
The rules and sentences shown as proof always come from the engine and the source record, never from the model.
A gene is off unless it is marked as on or a rule turns it on.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from .chat import Session
from .reasoner import forward_chain
from .rules import Rule, parse_rule
from .sources import JUDGE, PERSON, Sources
from .translate import OllamaBackend

MODEL, EFFORT = "claude-opus-5-6", "low"
OLLAMA = "http://localhost:11434"
KINDS = ("what if", "turned on by", "acts on", "none")

TO_COMMAND = """You turn a question about genes into one command for a rule engine. You do not answer the question.

kind:
- "what if": is a gene on or off, now or after a change? Also "what happens if ...".
- "turned on by": what controls a gene, or why is it on or off, with no change asked about?
- "acts on": what does a gene control?
- "none": anything else, such as drugs, diseases, opinions, or how the engine works.

targets: the genes asked about. For "what if" with no gene asked about ("what happens if BRAF is lost?"), leave it empty.
off: genes the question says are lost, deleted, knocked out, blocked or off. on: genes it says are on, active or added.
Write every gene as it is in the list of known genes, also when the question uses another name for it.
unknown: genes in the question that are not in the list under any name. Never replace such a gene with a similar one.
Earlier questions are given only to understand words such as "it" or "and if". Use "none" if the question stays unclear."""
COMMAND = {"type": "object", "additionalProperties": False, "required": ["kind", "targets", "on", "off", "unknown"],
           "properties": {"kind": {"type": "string", "enum": list(KINDS)},
                          **{k: {"type": "array", "items": {"type": "string"}} for k in ("targets", "on", "off", "unknown")}}}

TO_WORDS = """You put the result of a rule engine into plain English, as an answer to the question.

Use only the result. Add no fact, gene, cause or caution that is not in it, even if you know more about these genes.
Write one to three short sentences. Say first what the person asked for, then why. "NOT A -> B" means that A turns B off."""
WORDS_FORM = {"type": "object", "additionalProperties": False, "required": ["answer"], "properties": {"answer": {"type": "string"}}}


class AskError(Exception):
    """Something the person should read, such as a missing sign-in."""


class Claude:
    """Claude Code's `claude -p` with the sign-in of this computer, never an API key. No tools, no project files, no memory."""
    name = "Claude"

    def __init__(self) -> None:
        self.exe: Optional[str] = None

    @staticmethod
    def _env() -> Dict[str, str]:
        return {k: v for k, v in os.environ.items() if k == "CLAUDE_CODE_OAUTH_TOKEN"
                or not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_")) and k != "MAX_THINKING_TOKENS"}

    def _run(self, args: List[str], text: str = "", timeout: int = 120) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as empty:
            try:
                p = subprocess.run(args, input=text, capture_output=True, encoding="utf-8", timeout=timeout, cwd=empty, env=self._env())
            except subprocess.TimeoutExpired:
                raise AskError(f"Claude did not answer within {timeout} seconds. Ask again.") from None
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError:
            out = None
        if not isinstance(out, dict):
            raise AskError(f"Claude Code gave no result: {(p.stderr or p.stdout or 'no output').strip()[:300]}")
        return out

    def _sign_in(self) -> str:
        exe = shutil.which("claude")
        if not exe:
            raise AskError("Claude Code was not found on this computer. The other tabs work without it.")
        s = self._run([exe, "auth", "status"], timeout=60)
        if not s.get("loggedIn") or s.get("authMethod") not in ("claude.ai", "oauth_token"):
            raise AskError("Claude Code is not signed in with a Claude plan. Run in the Terminal: claude auth login")
        return exe

    def complete(self, system: str, prompt: str, schema: dict) -> Dict[str, Any]:
        self.exe = self.exe or self._sign_in()
        out = self._run([self.exe, "-p", "--model", MODEL, "--effort", EFFORT, "--system-prompt", system, "--json-schema", json.dumps(schema),
                         "--tools", "", "--setting-sources", "", "--settings", '{"switchModelsOnFlag": false}', "--strict-mcp-config",
                         "--no-session-persistence", "--output-format", "json"], prompt)
        if out.get("stop_reason") == "refusal":
            raise AskError("Claude declined this question.")
        if out.get("is_error") or not isinstance(out.get("structured_output"), dict):
            raise AskError(f"Claude Code stopped: {str(out.get('result') or out.get('errors') or out.get('subtype'))[:300]}")
        return out["structured_output"]


class Ollama:
    """An open-weight model that runs in Ollama. The same `complete` as Claude, so the chat works with either."""

    def __init__(self, name: str, url: str = OLLAMA) -> None:
        self.name, self.url = name, url

    def _thinks(self) -> bool:
        """Whether the model has a thinking switch. It is turned off here: the two small jobs do not need it."""
        req = urllib.request.Request(f"{self.url}/api/show", json.dumps({"model": self.name}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return "thinking" in (json.loads(r.read()).get("capabilities") or [])

    def complete(self, system: str, prompt: str, schema: dict) -> Dict[str, Any]:
        try:
            out = OllamaBackend(self.name, url=self.url, think=False if self._thinks() else None).complete(system, prompt, schema)
        except urllib.error.HTTPError as e:
            with e:
                if e.code == 404:
                    raise AskError(f"Ollama does not have the model {self.name}. Get it in the Terminal: ollama pull {self.name}") from None
                raise AskError(f"Ollama stopped with error {e.code}: {e.read().decode('utf-8', 'replace').strip()[:300]}") from None
        except (ValueError, KeyError, TypeError, AttributeError):
            raise AskError(f"{self.name} gave no usable answer. Ask again in other words, or choose another model.") from None
        except OSError as e:                                      # not running, or no answer in time
            raise AskError(f"Ollama did not answer at {self.url} ({getattr(e, 'reason', None) or e}). Open Ollama, then ask again.") from None
        if not isinstance(out, dict):
            raise AskError(f"{self.name} gave no usable answer. Ask again in other words, or choose another model.")
        return out


def ollama_models(url: str = OLLAMA) -> Optional[List[str]]:
    """The models in Ollama that can chat and run on that computer, or None if Ollama does not answer. No model is run."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=5) as r:
            found = [m for m in json.loads(r.read()).get("models") or [] if isinstance(m, dict) and isinstance(m.get("name"), str)]
    except (OSError, ValueError, AttributeError):
        return None
    def usable(m: Dict[str, Any]) -> bool:
        name, family = m["name"].lower(), str((m.get("details") or {}).get("family") or "").lower()
        return not (m.get("remote_host") or name.endswith("cloud") or "embed" in name or "bert" in family)   # a cloud model runs elsewhere
    return sorted(m["name"] for m in found if usable(m))


def pretty(rule: Rule) -> str:
    return str(rule).replace("~", "NOT ").replace(" & ", " AND ")


def listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# Words that say a gene is changed. The weak ones also describe a gene that is only asked about ("ERK is off because ...").
IS = r"(?:is|are|was|were|gets?|got|becomes?|stays?|being|been)"
LOST = r"(?:lost|loss|deleted|deletion|knock(?:ed)?[ -]?(?:out|down)|silenced|silencing|depleted|depletion|removed|missing|absent)"
LOSS_OF = r"(?:loss|deletion|knock[ -]?out|knock[ -]?down|silencing|depletion|removal|inhibition|absence) of"
WE_REMOVE = r"(?:we|you|i|to) (?:lose|delete|remove|knock out|knock down|silence|block|inhibit|turn off|switch off)"


def missed_changes(question: str, command: Dict[str, Any], genes: Sequence[str], on: Sequence[str]) -> List[Dict[str, str]]:
    """Changes that the question names in usual words but the command does not hold: [{"gene": "BRAF", "to": "off"}]."""
    if not genes:
        return []
    text, known = " ".join(question.split()), {g.lower(): g for g in genes}
    name = r"(?<![\w-])(?:" + "|".join(re.escape(g) for g in sorted(genes, key=len, reverse=True)) + r")(?!\w)"
    some = rf"({name}(?:(?: ?, ?(?:and |or )?| and | or | & ){name})*)"                       # "BRAF", "BRAF and MAP2K1"
    forms = [("off", False, rf"{some}(?: {IS})?(?: both)? {LOST}\b(?! by\b)"), ("off", False, rf"\b(?:{LOSS_OF}|without|{WE_REMOVE}) (?:both )?{some}"),
             ("off", True, rf"{some} {IS}(?: both)?(?: turned| switched)? (?:off|blocked|inhibited|inactivated|inactive)\b(?! by\b)"),
             ("on", False, rf"{some}(?: {IS})?(?: both)? (?:added|overexpressed|restored)\b(?! by\b)"), ("on", False, rf"\boverexpression of {some}"),
             ("on", True, rf"{some} {IS}(?: both)?(?: turned| switched)? (?:on|active|activated|present)\b(?! by\b)")]
    out: List[Dict[str, str]] = []
    for to, weak, form in forms:
        for m in re.finditer(form, text, re.I):
            supposed = re.search(r"\b(?:if|when|once|after|suppose) (?:the |both )*$", text[:m.start()], re.I)
            for g in (known[x.lower()] for x in re.findall(name, m.group(1), re.I)):
                asked_about = g in command["targets"] and (weak or command["kind"] == "turned on by") and not supposed
                no_change = to == "on" and g in on and g not in command["off"]
                if g not in command[to] and not asked_about and not no_change and all(x["gene"] != g for x in out):
                    out.append({"gene": g, "to": to})
    return out


def better_question(question: str, missed: List[Dict[str, str]], genes: Sequence[str]) -> str:
    """The changes that the text names, as a plain question, such as: What happens to ERK if BRAF is lost?"""
    # every gene counts as asked about, so "ERK is off because BRAF is lost" gives BRAF alone
    named = missed_changes(question, {"kind": "what if", "targets": list(genes), "on": [], "off": []}, genes, []) or missed
    changed = [x["gene"] for x in named]
    others = [g for g in genes if g not in changed and re.search(rf"(?<![\w-]){re.escape(g)}(?!\w)", question, re.I)]
    parts = []
    for to, word in (("off", "lost"), ("on", "on")):
        group = [x["gene"] for x in named if x["to"] == to]
        if group:
            parts.append(f"{listed(group)} {'is' if len(group) == 1 else 'are'} {word}")
    return f"What happens{' to ' + listed(others) if others else ''} if {' and '.join(parts)}?"


class Chat:
    def __init__(self, record: Optional[str] = None) -> None:
        self.sources = Sources(record)
        self.session = Session()                       # the same checks as in the engine session
        self.names: Dict[Rule, List[str]] = {}         # rule in the session -> the same rule in the record
        self.left_out: List[Dict[str, str]] = []
        accepted = self.sources.accepted()
        for text in accepted:
            rule = self.session._rule(parse_rule(text))
            if any(l.atom == rule.head for l in rule.body):
                self.left_out.append({"rule": pretty(rule), "why": f"{rule.head} is both a condition and the conclusion"})
                continue
            said = self.session._add_rule(rule)
            if said.startswith("Rejected"):
                self.left_out.append({"rule": pretty(rule), "why": said.split(": ", 1)[1]})
            else:
                self.names.setdefault(rule, []).append(text)
        self.waiting = len({r for r, _ in self.sources.readers}) - len(accepted)
        self.rules = self.session.rules
        self.heads = {r.head for r in self.rules}
        self.genes = sorted(self.heads | {l.atom for r in self.rules for l in r.body})

    def state(self) -> Dict[str, Any]:
        return {"rules": len(self.rules), "record": self.sources.path or "", "waiting": self.waiting, "left_out": self.left_out,
                "inputs": [g for g in self.genes if g not in self.heads], "genes": self.genes}

    # ---------- the engine's part
    def _proof(self, rule: Rule, note: str) -> Dict[str, Any]:
        said = [x for text in self.names[rule] for x in self.sources.of(text) if x["status"] == "accept"]
        return {"rule": pretty(rule), "note": note, "sources": [
            {"sentence": x["sentence"], "papers": x["papers"], "readers": x["readers"],
             "judge": x["verdicts"].get(JUDGE, {}).get("verdict", "not judged"),
             "person": x["verdicts"].get(PERSON, {}).get("verdict", "not reviewed")} for x in said]}

    def _chain(self, gene: str, trace: Dict[str, Rule], seen: List[Rule]) -> List[Rule]:
        """The rules that led to `gene`, first step first."""
        rule = trace.get(gene)
        if rule and rule not in seen:
            for l in sorted(rule.body):
                if l.positive:
                    self._chain(l.atom, trace, seen)
            seen.append(rule)
        return seen

    def run(self, command: Dict[str, Any], on: Sequence[str]) -> Dict[str, Any]:
        """One command -> {lines, proof}. `on`: the genes marked as on before any change."""
        kind, targets = command["kind"], list(dict.fromkeys(command["targets"]))
        lines: List[str] = []
        proof: List[Dict[str, Any]] = []
        if kind in ("turned on by", "acts on"):
            for g in targets:
                rules = [r for r in self.rules if (r.head == g if kind == "turned on by" else any(l.atom == g for l in r.body))]
                if not rules:
                    lines.append(f"No accepted rule says what turns {g} on." if kind == "turned on by" else f"No accepted rule says what {g} acts on.")
                elif kind == "turned on by":
                    lines.append(f"{g} is on if " + " OR ".join(f"({pretty(r).split(' -> ')[0]})" if len(rules) > 1 else pretty(r).split(" -> ")[0]
                                                                for r in rules) + ".")
                else:
                    lines += [f"{g} is a condition of the rule {pretty(r)}." for r in rules]
                proof += [self._proof(r, "") for r in rules]
            return {"lines": lines, "proof": proof}
        lost, added = set(command["off"]), set(command["on"])
        start = set(on)
        now = (start | added) - lost
        before = forward_chain(start, self.rules)
        after = forward_chain(now, [r for r in self.rules if r.head not in lost])          # a lost gene stays off whatever the rules say
        if lost or added:
            lines.append("Change: " + ", ".join([f"{g} is off" for g in sorted(lost)] + [f"{g} is on" for g in sorted(added - lost)]) + ".")
            if not targets:
                targets = [g for g in self.genes if g not in lost | added and (g in before.facts) != (g in after.facts)]
                if not targets:
                    lines.append("No other gene changes.")
        used: List[Rule] = []
        for g in targets:
            is_on = g in after.facts
            line = f"{g} is {'ON' if is_on else 'OFF'}"
            if lost or added:
                line += " (it was " + ("ON" if g in before.facts else "OFF") + " before the change)"
            if g in lost or g in now:
                line += ", because it was set that way" if g in lost or g in added else ", because it is marked as on"
            elif g not in self.heads:
                line += ", because it is not marked as on"
            lines.append(line + ".")
            if is_on:
                self._chain(g, after.trace, used)
            elif g not in lost:
                for r in self.rules:
                    if r.head == g:
                        unmet = [f"{l.atom} is {'off' if l.positive else 'on'}" for l in sorted(r.body) if not l.holds(after.facts)]
                        lines.append(f"The rule {pretty(r)} does not apply, because {listed(unmet)}.")
                        proof.append(self._proof(r, "does not apply: " + listed(unmet)))
        lines += [f"The rule {pretty(r)} applies." for r in used]
        return {"lines": lines, "proof": [self._proof(r, "applies") for r in used] + proof}

    # ---------- the language model's part
    def _command(self, question: str, earlier: Sequence[str], model: Any) -> Dict[str, Any]:
        asked = "".join(f"Earlier question: {q}\n" for q in earlier[-3:])
        got = model.complete(TO_COMMAND, f"Known genes: {', '.join(self.genes)}\n{asked}Question: {question}", COMMAND)
        if got.get("kind") not in KINDS or not all(isinstance(got.get(k), list) for k in ("targets", "on", "off", "unknown")):
            raise AskError(f"{model.name} did not give a usable command. Ask again in other words, or choose another model.")
        known = {g.lower(): g for g in self.genes}
        out: Dict[str, Any] = {"kind": got["kind"], "unknown": [str(g) for g in got["unknown"]]}
        for k in ("targets", "on", "off"):
            out[k] = [known[str(g).lower()] for g in got[k] if str(g).lower() in known]
            out["unknown"] += [str(g) for g in got[k] if str(g).lower() not in known]
        return out

    def _worded(self, question: str, lines: List[str], model: Any) -> str:
        """The model's words for the result, or '' if they cannot be used."""
        result = "\n".join(lines)
        try:
            said = model.complete(TO_WORDS, f"Question: {question}\n\nResult:\n{result}", WORDS_FORM).get("answer")
        except AskError:
            return ""
        if not isinstance(said, str):
            return ""
        # some small models repeat the question before the answer
        said = re.sub(r"^\W*" + r"\W+".join(map(re.escape, re.findall(r"\w+", question))) + r"\s*\?\W*", "", said, flags=re.I).strip()
        if not said:
            return ""
        allowed = set(re.findall(r"\w+", (result + " " + question).upper())) | {"AND", "NOT", "OFF", "THEN"}
        new = [w for w in re.findall(r"\b[A-Z][A-Z0-9]{2,}\w*", said) if w.upper() not in allowed]
        new += [g for g in self.genes if re.search(rf"(?<!\w){re.escape(g)}(?!\w)", said) and g.upper() not in allowed]
        return "" if new else said

    def answer(self, question: str, on: Sequence[str], model: Any, earlier: Sequence[str] = ()) -> Dict[str, Any]:
        """{answer, worded_by, warning, ask_instead, lines, proof, command}. worded_by: the model's name, or 'engine'.
        If the model missed a change that the question names, there is no answer and no proof, only a warning and, in
        ask_instead, a question that says the change plainly ('' if that is what the person asked)."""
        def plain(text: str, command: Optional[dict] = None) -> Dict[str, Any]:
            return {"answer": text, "worded_by": "engine", "warning": "", "ask_instead": "", "lines": [], "proof": [], "command": command}
        if not self.rules:
            return plain("There are no accepted rules yet, so there is nothing to answer from.")
        command = self._command(question, earlier, model)
        if command["unknown"]:
            return plain(f"No accepted rule mentions {listed(list(dict.fromkeys(command['unknown'])))}, so no rule answers this.", command)
        if command["kind"] == "none" or not (command["targets"] or command["kind"] == "what if" and (command["on"] or command["off"])):
            return plain("No rule answers this. I can say what turns a gene on, what it acts on, and what happens if a gene is on or lost.", command)
        missed = missed_changes(question, command, self.genes, on)
        if missed:
            told = [f"{g} is off" for g in command["off"]] + [f"{g} is on" for g in command["on"]]
            instead = better_question(question, missed, self.genes)
            same = instead.lower().rstrip("?") == " ".join(question.lower().split()).rstrip("? ")
            return {**plain("", command), "ask_instead": "" if same else instead,
                    "warning": f"Your text mentions a change to {listed([x['gene'] for x in missed])}, but {model.name} did not use it. "
                               f"It understood: {listed(told) if told else 'no change'}. So no answer is shown. "
                               + ("Try another model." if same else "Ask this instead:")}
        result = self.run(command, [g for g in on if g in self.genes])
        words = self._worded(question, result["lines"], model)
        return {"answer": words or " ".join(result["lines"]), "worded_by": model.name if words else "engine", "warning": "", "ask_instead": "", "command": command, **result}
