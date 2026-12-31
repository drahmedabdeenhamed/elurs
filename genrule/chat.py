# SPDX-License-Identifier: MIT
"""Interactive chat over the rule engine, in controlled English. No language model.

Run:  python3 -m genrule.chat
      python3 -m genrule.chat --record log/other.jsonl     keep the sources of the rules in another file
"""
from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
from typing import List, Optional, Set

from .cnl import CNLError, match_key, parse_cnl_rule, parse_literal, parse_literals, say, say_rule
from .data import Dataset, Example
from .engine import Engine
from .generators import SoftmaxGenerator
from .reasoner import forward_chain
from .rules import Literal, Rule, parse_rule
from .sentences import has_connective, rules_from_text, sentences
from .sources import DEFAULT, Sources
from .verifier import Verifier

HELP = """Commands (controlled English):
  fact: IL6 is high, CRP is high      add facts (use 'is not' to remove one)
  fact: the sun rises from the east   any phrase works; it becomes sun_rises_from_east
  rule: if IL6 is high and CRP is high then phase is acute
  Fever or high CRP leads to inflammation unless the patient is on steroids.
                                      any plain sentence with if/when/causes/leads to/because/so/
                                      only if/every ... is; 'or' and 'and' give several rules
  read notes.txt                      read every sentence in a text file as rules
  rule: IL6_high & CRP_high -> phase_acute
  why phase is acute?                 explain a conclusion step by step
  what if CRP is not high?            try a change without keeping it
  learn rules for phase_acute from data.csv   induce rules from a 0/1 CSV
  learn rules for phase_acute from data.csv with model    same, the engine's own trained generator
  learn rules for phase_acute from data.csv with claude   same, Claude proposes the rules
  learn rules for BAX from data.csv using TP53, not BCL2
                                      when you know the gene's 2 to 10 regulators: finds how they
                                      combine ('not' marks an inhibitor); often not exact with
                                      5 or more
  evidence: Loss of PTEN results in constitutive activation of AKT.
                                      read a literature sentence: genes (HGNC names and common
                                      families) and how they act on each other, as rules
  add 1 | add all                     keep rules from the last evidence, with their sentence
  use model training/zanudo/extracted/BreastCancerModel_ZanudoEtAl2020.json
                                      optional: also compare each finding with that model's rules
  use model off                       stop comparing
  show rules | show facts | show conclusions
  forget rule 2 | forget facts | reset
  save rules.txt | load rules.txt
  help | quit"""


PROMPT = "elur> "   # shown before each line you type; change it here


class Session:
    def __init__(self, record: Optional[str] = None) -> None:
        self.sources = Sources(record)  # sentences, papers, readers and verdicts; without a file: in memory only
        self.facts: Set[str] = set()
        self.rules: List[Rule] = []
        self.pending: List[str] = []   # suggestions offered by the last "why"
        self.names: dict = {}          # match key -> the atom name first used
        self.source: dict = {}         # rule -> where it came from (you / learned ... / loaded)
        self.steps: List[str] = []     # numbered steps of the last explanation
        self.lit_nodes: list = []      # nodes of the model loaded with 'use model'
        self.lit_graph: dict = {}
        self.evidence_rules: list = []  # (rule text, sentence) from the last 'evidence'

    # ---------- word-form matching (rise / rises / rising are one atom)
    def _atom(self, atom: str, register: bool = True) -> str:
        k = match_key(atom)
        if register:
            return self.names.setdefault(k, atom)
        return self.names.get(k, atom)

    def _lit(self, l: Literal, register: bool = True) -> Literal:
        return Literal(self._atom(l.atom, register), l.positive)

    def _rule(self, r: Rule) -> Rule:
        return Rule(frozenset(self._lit(l) for l in r.body), self._atom(r.head))

    # ---------- helpers
    def closure(self, facts: Optional[Set[str]] = None):
        return forward_chain(self.facts if facts is None else facts, self.rules)

    def _heads(self) -> Set[str]:
        return {r.head for r in self.rules}

    def _add_rule(self, rule: Rule, source: str = "you", sentence: str = "") -> str:
        """`sentence`: the text that states the rule. It goes into the source record, also for a second sentence of a known rule."""
        rule = self._rule(rule)
        if rule in self.rules:
            if sentence:
                self.sources.add(str(rule), sentence)
            return f"Already known: {say_rule(rule)}"
        neg_derived = [l.atom for l in rule.body if not l.positive and l.atom in self._heads()]
        if neg_derived:
            return (f"Rejected: 'not {neg_derived[0]}' refers to a concluded atom. "
                    "Negation is allowed only on input atoms, so results stay order-independent.")
        if any(not l.positive for r in self.rules for l in r.body if l.atom == rule.head):
            return (f"Rejected: another rule uses 'not {rule.head}', so {rule.head} must stay an input atom.")
        self.rules.append(rule)
        self.source[rule] = source
        if sentence:
            self.sources.add(str(rule), sentence)
        return f"Rule {len(self.rules)} added ({source.split(';')[0]}): {say_rule(rule)}"

    # ---------- commands
    def handle(self, line: str) -> str:
        t = line.strip()
        p = PROMPT.strip()
        while p and t.lower().startswith(p.lower()):   # pasted lines may carry the prompt ('elur> elur> fact: ...')
            t = t[len(p):].strip()
        if not t:
            return ""
        low = t.lower()
        pending, self.pending = self.pending, []
        steps, self.steps = self.steps, []
        if steps and low.isdigit() and not pending:
            k = int(low)
            if 1 <= k <= len(steps):
                return self.explain_step(steps[k - 1], k)
            return f"There is no step {k}; the last explanation had {len(steps)}."
        if pending:
            pick = None
            if low.rstrip("!. ") in ("yes", "y", "yeah", "yep", "ok"):
                pick = 0
            elif low.isdigit() and 1 <= int(low) <= len(pending):
                pick = int(low) - 1
            elif low.rstrip("!. ") in ("no", "n", "nope"):
                return "OK."
            if pick is not None:
                return self.cmd_why(pending[pick])
        try:
            if low in ("help", "?"):
                return HELP
            if low.startswith("fact"):
                return self.cmd_fact(t.split(":", 1)[1] if ":" in t else t[4:])
            if low.startswith("rule"):
                return self.cmd_text(t.split(":", 1)[1] if ":" in t else re.sub(r"^rules?\s+", "", t, flags=re.I))
            if "->" in t:
                return self._add_rule(parse_cnl_rule(t))
            if low.startswith("use model "):
                return self.cmd_use_model(t[10:].strip())
            if re.fullmatch(r"add (?:all|\d+(?:[ ,]+\d+)*)", low):
                return self.cmd_add_evidence(low[4:])
            if low.startswith("evidence"):
                return self.cmd_evidence(t.split(":", 1)[1] if ":" in t else t[8:])
            if low.startswith("read "):
                return self.cmd_read(t[5:].strip())
            if low.startswith("why"):
                return self.cmd_why(t[3:])
            if low.startswith("what if"):
                return self.cmd_whatif(t[7:])
            if low.startswith("learn"):
                return self.cmd_learn(t)
            if low == "show rules":
                return self.cmd_show_rules()
            if low == "show facts":
                return "Facts: " + (", ".join(sorted(self.facts)) or "none")
            if low in ("show conclusions", "show derived"):
                derived = sorted(self.closure().facts - self.facts)
                return "Concluded: " + (", ".join(derived) or "nothing yet")
            m = re.fullmatch(r"forget rule (\d+)", low)
            if m:
                k = int(m.group(1))
                if not 1 <= k <= len(self.rules):
                    return f"No rule {k}."
                r = self.rules.pop(k - 1)
                return f"Forgot rule {k}: {say_rule(r)}"
            if low == "forget facts":
                self.facts.clear(); return "Facts cleared."
            if low == "reset":
                self.facts.clear(); self.rules.clear(); self.names.clear(); return "Session reset."
            if low.startswith("save "):
                return self.cmd_save(t[5:].strip())
            if low.startswith("load "):
                return self.cmd_load(t[5:].strip())
            if has_connective(t):
                return self.cmd_text(t)
            return (f"I don't understand that as a command. To state it as a fact, type: fact: {t}\n"
                    "Type 'help' for the sentence forms I read.")
        except CNLError as e:
            return f"Could not read it: {e}"

    def cmd_use_model(self, path: str) -> str:
        from .literature import nodes_from_model_json, sign_graph
        if path.lower() in ("off", "none"):
            self.lit_nodes, self.lit_graph = [], {}
            return "Model comparison off; evidence reads gene names from HGNC."
        try:
            nodes, rules = nodes_from_model_json(path)
        except OSError as e:
            return f"Could not open {path}: {e.strerror or e}"
        self.lit_nodes, self.lit_graph = nodes, sign_graph(rules)
        return (f"Model loaded: {len(nodes)} nodes, {len(rules)} rules. Evidence now uses the model's node names "
                "and compares each finding with its rules ('use model off' to stop).")

    def cmd_evidence(self, passage: str) -> str:
        from .bulk import _joint, _side_by_side
        from .literature import as_rule, atom, check, extract, split_sentences
        passage = passage.strip()
        if self.lit_nodes:
            nodes = self.lit_nodes
        else:
            from .lexicon import nodes_for
            try:
                nodes = nodes_for(passage)
            except FileNotFoundError as e:
                return str(e)
        found = extract(_side_by_side(passage, nodes), nodes)
        joint = _joint([(it, False) for it in found], nodes)     # 'A and B together activate C': one rule, as in bulk.py
        self.evidence_rules = []
        if not found:
            names = ", ".join(n.id for n in nodes)
            return ("No interaction stated between two genes." + (f" (Genes named: {names}.)" if names else ""))
        said = {n.id: n.names[0] for n in nodes if n.names}
        def label(text, nid):          # 'RPS6KB1' -> 'RPS6KB1 (S6K1)' when the sentence used another name
            other = said.get(nid, nid)
            return text.replace(nid, f"{nid} ({other})", 1) if other.lower() != nid.lower() and nid in text else text
        lines = []
        for it in found:
            # the whole sentence as it was typed; the reader may have respelled it or taken only a part
            said_in = next((p for p in split_sentences(passage) if it.sentence in p and p in passage), passage)
            if (it.sentence, it.a, it.b) in joint:
                group, cue = joint[(it.sentence, it.a, it.b)]
                rule = str(Rule(frozenset(Literal(atom(g)) for g in group), atom(it.b)))
                if (rule, said_in) not in self.evidence_rules:
                    self.evidence_rules.append((rule, said_in))
                    lines.append(f"{len(self.evidence_rules)}. {' and '.join(group)} \u2192 {it.b}    rule: {rule}  (from '{cue}': all of them are needed)")
                continue
            arrow, rule = as_rule(it)
            arrow = label(label(arrow, it.a), it.b)
            amt = f", amount {it.q2}" if it.q2 not in ("not stated", "") else ""
            extra = f"  [{check(it, self.lit_graph)}]" if self.lit_graph else ""
            if rule:
                self.evidence_rules.append((rule, said_in))
                lines.append(f"{len(self.evidence_rules)}. {arrow}    rule: {rule}{extra}  (from '{it.trigger}'{amt})")
            else:
                lines.append(f"-  {arrow}    no rule: the link has no direction or sign{extra}  (from '{it.trigger}')")
        if self.evidence_rules:
            lines.append("Type 'add all' or 'add 1' to keep rules.")
        return "\n".join(lines)

    def cmd_add_evidence(self, which: str) -> str:
        if not self.evidence_rules:
            return "No rules from evidence to add. Read a sentence first: evidence: <sentence>"
        picks = range(1, len(self.evidence_rules) + 1) if which.strip() == "all" else \
            [int(x) for x in re.split(r"[ ,]+", which.strip()) if x]
        out = []
        for k in picks:
            if not 1 <= k <= len(self.evidence_rules):
                out.append(f"There is no rule {k}.")
                continue
            text, sent = self.evidence_rules[k - 1]
            out.append(self._add_rule(parse_rule(text), source="evidence; read from a sentence", sentence=sent))
        return "\n".join(out)

    def add_read(self, rule: str, text: str) -> str:
        """A rule that the web page read from `text`, added with that text as its source."""
        from .bulk import _PREFIX
        if "->" in text:                                     # typed as a rule: there is no sentence behind it
            return self._add_rule(parse_cnl_rule(rule))
        return self._add_rule(parse_cnl_rule(rule), source="read; read from a sentence", sentence=_PREFIX.sub("", text.strip()))

    def cmd_text(self, text: str) -> str:
        """Plain sentences -> rules (see sentences.py)."""
        if "->" in text:
            return self._add_rule(parse_cnl_rule(text))
        rules = rules_from_text(text, known=self.names.values())
        return "\n".join(self._add_rule(r) for r in rules)

    def cmd_read(self, path: str) -> str:
        """Read a plain-text file of sentences; lines starting with # are skipped."""
        with open(path) as f:
            text = "\n".join(l for l in f.read().splitlines() if not l.strip().startswith("#"))
        out, n = [], 0
        for s in sentences(text):
            try:
                msgs = [self._add_rule(r) for r in rules_from_text(s, known=self.names.values())]
                n += sum(m.startswith("Rule") for m in msgs)
            except CNLError as e:
                out.append(f"  skipped: {e}")
        return "\n".join([f"Read {n} rules from {path}"] + out)

    def cmd_fact(self, text: str) -> str:
        lits = [self._lit(l) for l in parse_literals(text)]
        before = self.closure().facts
        for l in lits:
            if l.positive:
                self.facts.add(l.atom)
            else:
                self.facts.discard(l.atom)
        after = self.closure().facts
        out = ["Facts: " + (", ".join(sorted(self.facts)) or "none")]
        new = sorted((after - before) - self.facts)
        if new:
            out.append("Now concluded: " + ", ".join(new))
        return "\n".join(out)

    def cmd_why(self, text: str) -> str:
        words = text.strip().split()
        if words and words[0].lower() in ("is", "are", "does", "do"):
            words = words[1:]          # "why is the sun rising?" -> "the sun rising"
        lit = self._lit(parse_literal(" ".join(words)), register=False)
        cl = self.closure()
        if not lit.positive:
            if lit.atom in cl.facts:
                return f"No: {lit.atom} holds.\n" + "\n".join("  " + s for s in cl.explain(lit.atom))
            return f"{say(lit)}: {lit.atom} is neither given nor concluded."
        if lit.atom not in cl.facts:
            blocking = [r for r in self.rules if r.head == lit.atom]
            label = say(lit) if say(lit) == lit.atom else f"{say(lit)} ({lit.atom})"
            msg = f"{label} does not follow from the current facts and rules."
            known = sorted(cl.facts | {r.head for r in self.rules} | {l.atom for r in self.rules for l in r.body})
            # suggest other names only when this one is unknown; a known atom just isn't derived yet
            near = [] if lit.atom in known else [a for a in suggest(lit.atom, known) if a != lit.atom]
            if near:
                self.pending = near
                if len(near) == 1:
                    msg += f"\nDid you mean: {near[0]}? (yes/no)"
                else:
                    msg += "\nDid you mean: " + ", ".join(f"{i}) {a}" for i, a in enumerate(near, 1)) + "? (yes = 1, or type a number)"
            if blocking:
                missing = []
                for r in blocking:
                    unmet = [say(l) for l in sorted(r.body) if not l.holds(cl.facts)]
                    missing.append(f"  rule '{say_rule(r)}' needs: {', '.join(unmet)}")
                msg += "\n" + "\n".join(missing)
            return msg
        steps = cl.explain(lit.atom)
        self.steps = steps
        return (f"{say(lit)}, because:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(steps, 1))
                + "\n(type a step number for details)")

    def explain_step(self, step: str, k: int) -> str:
        if step.endswith(" (given)"):
            atom = step[: -len(" (given)")]
            return f"Step {k}: {say(Literal(atom))} ({atom}) is a fact you stated; nothing derives it."
        r = next((r for r in self.rules if str(r) == step), None)
        if r is None:
            return f"Step {k}: {step}"
        n = self.rules.index(r) + 1
        src = self.source.get(r, "you")
        origin = {"you": "you added it", "loaded": "it was loaded from a file"}.get(src, src.split("; ", 1)[-1])
        cl = self.closure()
        held = ", ".join(f"{say(l)} ({'holds' if l.holds(cl.facts) else 'does not hold'})" for l in sorted(r.body))
        return (f"Step {k} is rule {n}: {say_rule(r)}\n"
                f"  origin: {origin}\n"
                + "".join(f"  source: {x}\n" for x in self.sources.tell(str(r))) +
                f"  conditions now: {held}\n"
                f"  so it concludes: {say(Literal(r.head))}")

    def cmd_whatif(self, text: str) -> str:
        lits = [self._lit(l, register=False) for l in parse_literals(text)]
        trial = set(self.facts)
        for l in lits:
            (trial.add if l.positive else trial.discard)(l.atom)
        now, then = self.closure().facts, self.closure(trial).facts
        gained = sorted((then - now) - trial)
        lost = sorted((now - then) - set(self.facts))
        out = [f"If {', '.join(say(l) for l in lits)} (not saved):"]
        out.append("  newly concluded: " + (", ".join(gained) or "nothing"))
        out.append("  no longer concluded: " + (", ".join(lost) or "nothing"))
        return "\n".join(out)

    def cmd_learn(self, text: str) -> str:
        if re.search(r"\susing\b", text, re.I):
            return self.cmd_learn_table(text)
        m = re.fullmatch(r"learn rules for\s+(.+?)\s+from\s+(\S+?)(?:\s+with\s+(claude|model))?", text.strip(), re.I)
        if not m:
            return "Use: learn rules for <target> from <file.csv> [with model | with claude | using <regulators>]"
        target = parse_literal(m.group(1)).atom
        data = load_csv(m.group(2), target)
        if m.group(3) and m.group(3).lower() == "model":
            try:
                from .learned import LearnedGenerator
            except ImportError:
                return "The trained generator needs numpy: pip install numpy"
            gen = LearnedGenerator(max_body=2, allow_negation=False)
        elif m.group(3):
            from .llm import ClaudeBackend, LLMError, LLMGenerator
            try:
                gen = LLMGenerator(ClaudeBackend(), max_body=2, allow_negation=False)
            except LLMError as e:
                return f"Cannot use Claude: {e}"
        else:
            gen = SoftmaxGenerator(max_body=2, allow_negation=False)
        res = Engine(gen, Verifier(min_support=5, min_confidence=0.75)).run(data)
        out = [f"Learned from {len(data.examples)} rows ({data.positives} with {target}):"]
        for h in res.history:
            if h.verdict and h.verdict.accepted:
                r = parse_rule(h.proposal)
                src = (f"learned; learned from {m.group(2)}: applies to {h.verdict.support} rows, "
                       f"right on {h.verdict.confidence:.0%} of them")
                out.append("  " + self._add_rule(r, source=src))
        out.append(f"Training accuracy: {accuracy_str(res.rules, data)}")
        rej = [h for h in res.history if h.verdict and not h.verdict.accepted]
        if rej:
            out.append(f"Rejected {len(rej)} proposal(s), e.g. {rej[0].proposal} ({rej[0].verdict.reason})")
        return "\n".join(out)

    def cmd_learn_table(self, text: str) -> str:
        """Known regulators: a lookup table shortened into rules (genrule.tablelearn) for 2 to 4 of them, a nested rule
        (genrule.nestedlearn) for 5 to 10. Adds all of the gene's rules or none."""
        from .nestedlearn import learn_nested
        from .tablelearn import MAX_REGULATORS, learn_table
        m = re.fullmatch(r"learn rules for\s+(.+?)\s+from\s+(.+?)\s+using\s+(.+)", text.strip(), re.I)
        if not m:
            return "Use: learn rules for <gene> from <file.csv> using <activator>, not <inhibitor>"
        path = m.group(2).strip("'\"")
        goal, regs = parse_literal(m.group(1)), parse_literals(m.group(3))
        if not goal.positive:
            return "Name the gene without 'not'."
        cols = csv_columns(path)
        gene, signs = find_column(cols, goal.atom, path), {}
        for l in regs:
            c = find_column(cols, l.atom, path)
            if c in signs:
                return f"{c} is listed twice."
            signs[c] = l.positive
        if gene in signs:
            return f"{gene} cannot be its own regulator here: the engine does not allow a rule that concludes one of its own conditions."
        if len(signs) == 1:
            return f"This needs 2 to {MAX_REGULATORS} regulators; you gave 1."
        if len(signs) > MAX_REGULATORS:
            return f"This needs 2 to {MAX_REGULATORS} regulators; you gave {len(signs)}."
        nested = len(signs) > 4                          # tested separately: TRAINING_DATA.md, sections 23 to 26
        atom = {c: parse_literal(c).atom for c in [gene, *signs]}
        if len({match_key(a) for a in atom.values()}) < len(atom):
            return "Two of these names count as the same name in the engine. Rename one of the columns."
        raw = load_csv(path, gene, only=list(signs))
        data = Dataset(tuple(atom[c] for c in signs), atom[gene],
                       [Example(frozenset(atom[c] for c in e.facts), e.label) for e in raw.examples])
        res = (learn_nested if nested else learn_table)(data, {atom[c]: s for c, s in signs.items()})
        n = len(data.examples)
        out = [f"Learned from {n} rows ({data.positives} with {atom[gene]}):"]
        if nested:
            out[:0] = ["Often not exact: in testing on six unseen models, this method got the full rule right for about 3 in 10 genes "
                       "of this size. Check these rules before you rely on them."]
            out.append("  Checked in this order, the first match decides: " + "; ".join(map(str, res.steps))
                       + f"; otherwise {'ON' if res.default else 'OFF'}")
        if not res.rules or not res.rules[0].rule.body:
            state = "on" if res.rules else "off"
            out.append(f"  No rule added: {atom[gene]} comes out {state} for every combination of these regulators.")
        else:
            new, notes = [self._rule(r.rule) for r in res.rules], []
            for r in res.rules:
                right = f"right on {r.on / r.observations:.0%} of them" if r.observations else "so it is a guess"
                notes.append(f"applies to {r.observations} rows, {right}")
            head = new[0].head
            other = [r for r in self.rules if r.head == head and r not in new]
            warn = " (nested rule, often not exact)" if nested else ""
            before, blocked, said = (list(self.rules), dict(self.source)), "", []
            if other:
                blocked = f"the session already has other rules for {head} ({len(other)}). Use 'forget rule <number>' first."
            for rule, note in zip(new, notes):
                if not blocked:
                    said.append(self._add_rule(rule, source=f"learned; learned from {path} with known regulators{warn}: {note}"))
                    if said[-1].startswith("Rejected: "):
                        blocked = said[-1][len("Rejected: "):]
            if blocked:
                self.rules, self.source = before
                said = [say_rule(rule) for rule in new]
                out.append(f"None of these rules were added: {blocked}")
            for r, line, note in zip(res.rules, said, notes):
                out += ["  " + line, "    " + note]
                if r.observations and r.uncertain:
                    out.append(f"    partly a guess: {r.unseen} of its {r.combinations} on/off combinations never appear in the data")
            for c, activator in signs.items():
                if any(l.atom == atom[c] and l.positive != activator for r in res.rules for l in r.rule.body):
                    out.append(f"Note: you gave {atom[c]} as an {'activator' if activator else 'inhibitor'}, "
                               "but some of these rules use it the other way.")
        seen = res.combinations - res.unseen
        out.append(f"All {seen} on/off combinations were seen in the data." if not res.unseen else
                   f"{res.unseen} of {res.combinations} on/off combinations never appear in the data. "
                   + ("For those the nested rule is a prediction." if nested else
                      "For those I used the simple guess: on if any activator is on and no inhibitor is."))
        return "\n".join(out)

    def cmd_show_rules(self) -> str:
        if not self.rules:
            return "No rules yet."
        return "\n".join(f"  {i}. {say_rule(r)}" for i, r in enumerate(self.rules, 1))

    def cmd_save(self, path: str) -> str:
        with open(path, "w") as f:
            f.write("\n".join(str(r) for r in self.rules) + "\n")
            if self.facts:
                f.write("facts: " + ", ".join(sorted(self.facts)) + "\n")
        return f"Saved {len(self.rules)} rules to {path}"

    def cmd_load(self, path: str) -> str:
        n = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("facts:"):
                    self.facts.update(self._atom(a.strip()) for a in line[6:].split(",") if a.strip())
                else:
                    msg = self._add_rule(parse_rule(line), source="loaded")
                    n += msg.startswith("Rule")
        return f"Loaded {n} rules from {path}"


def _stems(atom: str):
    """3-letter word stems; words of 1-2 letters ('it', 'is') carry no meaning unless nothing else is left."""
    words = [w for w in atom.split("_") if w]
    long = [w for w in words if len(w) > 2] or words
    return {w[:3].lower() for w in long}


def suggest(atom: str, known, n: int = 3):
    """Known atoms sharing word stems with `atom`, best first; falls back to spelling similarity."""
    a = _stems(atom)
    scored = []
    for k in known:
        b = _stems(k)
        if a & b:
            scored.append((len(a & b) / len(a | b), k))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = [k for _, k in scored[:n]]
    for k in difflib.get_close_matches(atom, known, n=n, cutoff=0.6):
        if k not in out and len(out) < n:
            out.append(k)
    return out


def accuracy_str(rules, data) -> str:
    from .verifier import accuracy
    return f"{accuracy(rules, data):.3f}"


def csv_columns(path: str) -> List[str]:
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            return next(csv.reader(f), [])
    except OSError as e:
        raise CNLError(f"{path}: {e.strerror or e}")


def find_column(cols: List[str], atom: str, path: str) -> str:
    """The column a typed name means: same name first, then the same name in other letter case."""
    def norm(c):
        try:
            return parse_literal(c).atom
        except CNLError:
            return ""
    for same in (lambda c: norm(c) == atom, lambda c: norm(c).lower() == atom.lower()):
        hits = [c for c in cols if same(c)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise CNLError(f"{path} has more than one column for '{atom}'")
    raise CNLError(f"{path} has no column '{atom}' (columns: {', '.join(cols)})")


def load_csv(path: str, target: str, only: Optional[List[str]] = None) -> Dataset:
    """`only`: read just these columns besides the target, so the file may hold others (sample names, numbers)."""
    truthy = {"1", "true", "yes", "t", "y"}
    falsy = {"0", "false", "no", "f", "n", ""}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise CNLError(f"{path} has no rows")
    cols = list(rows[0].keys())
    if target not in cols:
        raise CNLError(f"{path} has no column '{target}' (columns: {', '.join(cols)})")
    if only is not None:
        cols = [*only, target]
    atoms = tuple(c for c in cols if c != target)
    examples = []
    for i, row in enumerate(rows, 2):
        vals = {}
        for c in cols:
            v = (row[c] or "").strip().lower()
            if v in truthy:
                vals[c] = True
            elif v in falsy:
                vals[c] = False
            else:
                raise CNLError(f"{path} line {i}, column {c}: '{row[c]}' is not 0/1 or true/false")
        examples.append(Example(frozenset(a for a in atoms if vals[a]), vals[target]))
    return Dataset(atoms, target, examples)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Chat with the rule engine.")
    ap.add_argument("--record", default=DEFAULT, help="file that keeps the sources of the rules (%(default)s)")
    s = Session(ap.parse_args(argv).record)
    print("ELURS chat. Type 'help' for sentence forms, 'quit' to exit.")
    while True:
        try:
            line = input(PROMPT)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip().lower() in ("quit", "exit"):
            break
        out = s.handle(line)
        if out:
            print(out)


if __name__ == "__main__":
    main()
