# SPDX-License-Identifier: MIT
"""ELURS: from sentences to IF-THEN rules, and answers with their sources."""
from .rules import Literal, Rule, STOP, parse_rule
from .reasoner import forward_chain, Closure
from .data import Dataset, Example
from .verifier import Verifier, accuracy, utility
from .generators import Context, Generator, RandomGenerator, SoftmaxGenerator, candidate_rules
from .engine import Engine, RunResult
from .benchmarks import planted, recovery, evaluate
from .llm import ClaudeBackend, LLMError, LLMGenerator, ScriptedBackend, rule_schema

__version__ = "0.3.0"
