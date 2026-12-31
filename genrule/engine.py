# SPDX-License-Identifier: MIT
"""The unified loop: propose (induction) -> verify -> chain (deduction) -> feed back."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .data import Dataset
from .generators import Context, Generator
from .reasoner import forward_chain
from .rules import Rule, _Stop
from .verifier import Verdict, Verifier, accuracy, utility


@dataclass
class StepRecord:
    step: int
    proposal: str
    verdict: Optional[Verdict]


@dataclass
class RunResult:
    rules: List[Rule]
    history: List[StepRecord] = field(default_factory=list)

    @property
    def soundness_rate(self) -> float:
        judged = [h for h in self.history if h.verdict is not None]
        return sum(h.verdict.accepted for h in judged) / len(judged) if judged else 0.0


@dataclass
class Engine:
    generator: Generator
    verifier: Verifier = field(default_factory=Verifier)
    max_steps: int = 200
    patience: int = 50  # consecutive rejections before stopping

    def _context(self, data: Dataset, rules: List[Rule], rejected, step: int) -> Context:
        """`rejected` maps each rejected rule to the verifier's reason."""
        fn, fp = [], []
        for e in data.examples:
            derived = data.target in forward_chain(e.facts, rules).facts
            if e.label and not derived:
                fn.append(e)
            elif derived and not e.label:
                fp.append(e)
        return Context(data, list(rules), fn, fp, set(rejected), step, dict(rejected))

    def run(self, data: Dataset, verbose: bool = False) -> RunResult:
        rules: List[Rule] = []
        rejected = {}
        result = RunResult(rules)
        misses = 0
        for step in range(self.max_steps):
            ctx = self._context(data, rules, rejected, step)
            proposal = self.generator.propose(ctx)
            if isinstance(proposal, _Stop):
                result.history.append(StepRecord(step, "<STOP>", None))
                if verbose:
                    print(f"[{step:3d}] <STOP>")
                break
            verdict = self.verifier.check(proposal, rules, data)
            result.history.append(StepRecord(step, str(proposal), verdict))
            if verbose:
                mark = "+" if verdict.accepted else "x"
                print(f"[{step:3d}] {mark} {proposal}   ({verdict.reason}; support={verdict.support}, conf={verdict.confidence:.2f})")
            if verdict.accepted:
                rules.append(proposal)
                misses = 0
            else:
                rejected[proposal] = verdict.reason
                misses += 1
                if misses >= self.patience:
                    break
        result.rules = rules
        return result
