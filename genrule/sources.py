# SPDX-License-Identifier: MIT
"""Where each rule came from: its sentence, paper, readers and verdicts. No language model.

    s = Sources("log/sources.jsonl")          # without a path: kept in memory only, nothing is written
    s.add("~MDM2 -> TP53", "MDM2 inhibits TP53.", reader="word-based rules", paper="PMID 123")
    s.verdict("~MDM2 -> TP53", "MDM2 inhibits TP53.", by=JUDGE, verdict="accept")
    s.of("~MDM2 -> TP53")                     # [{sentence, papers, readers, verdicts, status}]

The file has one JSON line per event and lines are only ever added, so the history stays. When two lines disagree, the later
one counts. A person's verdict counts over the judge's.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .rules import parse_rule

DEFAULT = os.path.join("log", "sources.jsonl")
WORDS, JUDGE, PERSON = "word-based rules", "Claude judge", "person"
VERDICTS = ("accept", "reject", "unsure", "covered")     # covered: an accepted AND rule from the same sentence already holds it


def tidy(sentence: str) -> str:
    return " ".join(sentence.split())


def same_form(rule: str) -> str:
    """'B & A->C' and 'A & B -> C' are one rule."""
    return str(parse_rule(rule))


class Sources:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self.readers: Dict[Tuple[str, str], List[str]] = {}               # (rule, sentence) -> who read it
        self.papers: Dict[str, List[str]] = {}                            # sentence -> papers
        self.reads: Dict[Tuple[str, str], str] = {}                       # (sentence, reader) -> settings of the last full reading
        self.verdicts: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}   # (rule, sentence) -> {by: event}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    try:
                        self._apply(json.loads(line))
                    except (ValueError, KeyError, TypeError) as e:
                        raise SystemExit(f"{path}, line {n} cannot be read ({e}). Repair or remove that line. Nothing was changed.")

    # ---------- events
    def _apply(self, e: Dict[str, Any]) -> None:
        s = e["sentence"]
        if e["kind"] == "read":                                           # everything one reader found: replaces its earlier reading
            for key in [k for k, who in self.readers.items() if k[1] == s and e["reader"] in who]:
                self.readers[key].remove(e["reader"])
                if not self.readers[key]:
                    del self.readers[key]
            self.reads[s, e["reader"]] = e["settings"]
            for r in e["rules"]:
                self._reader(r, s, e["reader"])
        elif e["kind"] == "rule":
            self._reader(e["rule"], s, e["reader"])
        elif e["kind"] == "verdict":
            self.verdicts.setdefault((e["rule"], s), {})[e["by"]] = e
        elif e["kind"] != "paper":
            raise ValueError(f"unknown kind {e['kind']!r}")
        if e.get("paper") and e["paper"] not in self.papers.setdefault(s, []):
            self.papers[s].append(e["paper"])

    def _reader(self, rule: str, sentence: str, reader: str) -> None:
        who = self.readers.setdefault((rule, sentence), [])
        if reader not in who:
            who.append(reader)

    def _write(self, **event: Any) -> None:
        event["date"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._apply(event)

    # ---------- writing
    def add(self, rule: str, sentence: str, reader: str = WORDS, paper: str = "") -> None:
        """One rule of a sentence. Writes nothing if all of this is known."""
        rule, sentence = same_form(rule), tidy(sentence)
        if reader not in self.readers.get((rule, sentence), []) or paper and paper not in self.papers.get(sentence, []):
            self._write(kind="rule", rule=rule, sentence=sentence, reader=reader, paper=paper)

    def add_read(self, sentence: str, reader: str, settings: str, rules: List[str], paper: str = "") -> None:
        """All rules that one reader found in a sentence, also when it found none."""
        rules, sentence = list(dict.fromkeys(same_form(r) for r in rules)), tidy(sentence)
        self._write(kind="read", sentence=sentence, reader=reader, settings=settings, rules=rules, paper=paper)

    def add_paper(self, sentence: str, paper: str) -> None:
        sentence = tidy(sentence)
        if paper and paper not in self.papers.get(sentence, []):
            self._write(kind="paper", sentence=sentence, paper=paper)

    def verdict(self, rule: str, sentence: str, by: str, verdict: str, problem: str = "", reason: str = "", quote: str = "",
                settings: str = "") -> None:
        if verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r}")
        self._write(kind="verdict", rule=same_form(rule), sentence=tidy(sentence), by=by, verdict=verdict, problem=problem,
                    reason=reason, quote=quote, settings=settings)

    # ---------- asking
    def was_read(self, sentence: str, reader: str, settings: str) -> bool:
        return self.reads.get((tidy(sentence), reader)) == settings

    def rules_in(self, sentence: str, reader: str = "") -> List[str]:
        return [r for (r, s), who in self.readers.items() if s == tidy(sentence) and (not reader or reader in who)]

    def judged(self, rule: str, sentence: str, settings: str, by: str = JUDGE) -> str:
        """The saved verdict made with these settings, or ''."""
        e = self.verdicts.get((same_form(rule), tidy(sentence)), {}).get(by)
        return e["verdict"] if e and e["settings"] == settings else ""

    def of(self, rule: str) -> List[Dict[str, Any]]:
        """Every sentence that states the rule."""
        rule, out = same_form(rule), []
        for (r, s), who in self.readers.items():
            if r == rule:
                v = self.verdicts.get((r, s), {})
                last = v.get(PERSON) or v.get(JUDGE)
                out.append({"sentence": s, "papers": self.papers.get(s, []), "readers": who, "verdicts": v,
                            "status": last["verdict"] if last else "not judged"})
        return out

    def accepted(self) -> List[str]:
        """Rules that the judge, or a person, accepted for at least one sentence."""
        return [r for r in dict.fromkeys(r for r, _ in self.readers) if any(x["status"] == "accept" for x in self.of(r))]

    def tell(self, rule: str) -> List[str]:
        """The sources of a rule as lines of text."""
        out = []
        for x in self.of(rule):
            v = x["verdicts"]
            out.append(f"\"{x['sentence']}\" (paper: {', '.join(x['papers']) or 'not given'}; read by: {', '.join(x['readers'])}; judge: "
                       + (v[JUDGE]["verdict"] if JUDGE in v else "not judged")
                       + f"; person: {v[PERSON]['verdict'] if PERSON in v else 'not reviewed'})")
        return out
