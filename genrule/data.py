# SPDX-License-Identifier: MIT
"""Datasets: each example is a set of true input atoms plus a boolean label for the target atom."""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Sequence, Tuple


@dataclass(frozen=True)
class Example:
    facts: FrozenSet[str]
    label: bool


@dataclass
class Dataset:
    atoms: Tuple[str, ...]          # input atoms the generator may use in bodies
    target: str                     # atom to explain
    examples: List[Example]

    def split(self, frac: float = 0.7) -> Tuple["Dataset", "Dataset"]:
        k = int(len(self.examples) * frac)
        return (Dataset(self.atoms, self.target, self.examples[:k]),
                Dataset(self.atoms, self.target, self.examples[k:]))

    @property
    def positives(self) -> int:
        return sum(e.label for e in self.examples)
