# SPDX-License-Identifier: MIT
"""Phases 2-3: the engine's own trained rule generator. No API, no network.

A rule is written as a sequence of tokens, one decision at a time:
    ADD(literal) ... ADD(literal) END        -> a rule for the target
    STOP                                     -> end of the rule set (only on an empty body)
so  p(r_t | D, F_t, R_<t) = prod_k p(a_k | D, F_t, R_<t, partial body).

The policy never sees atom names. Every candidate token is described by statistics
computed on the data in the current state (how many uncovered positives it would keep,
how many negatives it would let through, confidence, support, ...). One trained model
therefore works on any dataset, whatever its atoms are called and however many there are.
The model is an MLP of any depth scoring each candidate; a softmax over the valid tokens gives
the policy. Training lives in train.py. Weights are plain JSON.

Needs numpy (pip install numpy); the rest of the package stays stdlib-only.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .data import Dataset
from .generators import Context, Proposal
from .rules import STOP, Literal, Rule

N_FEATURES = 18
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(__file__), "models", "rulegen_logic.json")


# ---------------------------------------------------------------- state and features

class TaskArrays:
    """Dense views of a dataset, computed once per run."""

    def __init__(self, data: Dataset, allow_negation: bool) -> None:
        self.atoms = list(data.atoms)
        self.index = {a: i for i, a in enumerate(self.atoms)}
        X = np.array([[a in e.facts for a in self.atoms] for e in data.examples], dtype=bool).reshape(len(data.examples), len(self.atoms))
        self.y = np.array([e.label for e in data.examples], dtype=bool)
        self.lits: List[Literal] = [Literal(a, True) for a in self.atoms]
        cols = [X]
        if allow_negation:
            self.lits += [Literal(a, False) for a in self.atoms]
            cols.append(~X)
        self.L = np.concatenate(cols, axis=1)          # examples x literals: does literal hold?
        self.n = len(self.y)
        self.n_neg = max(1, int((~self.y).sum()))

    def fires(self, body) -> np.ndarray:
        m = np.ones(self.n, dtype=bool)
        for l in body:
            i = self.index[l.atom]
            m &= self.L[:, i] if l.positive else ~self.L[:, i]
        return m


def _stats(cov: np.ndarray, fn: np.ndarray, y: np.ndarray, n_fn: int, n_neg: int):
    """cov: (..., examples) bool. Returns fn coverage share, negative share, confidence, support."""
    sup = cov.sum(-1)
    fn_c = (cov & fn).sum(-1) / max(1, n_fn)
    neg_c = (cov & ~y).sum(-1) / n_neg
    conf = (cov & y).sum(-1) / np.maximum(1, sup)
    return fn_c, neg_c, conf, sup


def action_features(T: TaskArrays, fn: np.ndarray, body: Sequence[Literal], max_body: int,
                    min_support: int, min_conf: float, step_frac: float, acc: float
                    ) -> Tuple[np.ndarray, List[object]]:
    """Feature rows for every token valid in this state; the matching action list holds
    Literal (ADD), "END" or "STOP"."""
    n_fn = int(fn.sum())
    fb = T.fires(body)
    fn_b, neg_b, conf_b, sup_b = _stats(fb, fn, T.y, n_fn, T.n_neg)
    lsup = lambda s: np.log1p(s) / math.log1p(T.n)
    used = {l.atom for l in body}
    k = len(body)
    rows, acts = [], []
    if k < max_body:
        idx = [i for i, l in enumerate(T.lits) if l.atom not in used]
        if idx:
            cov = (fb[:, None] & T.L[:, idx]).T                   # candidates x examples
            fn_c, neg_c, conf, sup = _stats(cov, fn, T.y, n_fn, T.n_neg)
            F = np.zeros((len(idx), N_FEATURES))
            F[:, 0] = 1.0                                         # ADD
            F[:, 3] = fn_c
            F[:, 4] = neg_c
            F[:, 5] = conf
            F[:, 6] = lsup(sup)
            F[:, 7] = sup >= min_support
            F[:, 8] = conf >= min_conf
            F[:, 9] = fn_c / max(fn_b, 1e-9)                      # share of the body's positives kept
            F[:, 10] = conf - conf_b                              # confidence gain over the body
            F[:, 11] = [not T.lits[i].positive for i in idx]
            F[:, 12] = k / max_body
            F[:, 13] = (k + 1) == max_body
            F[:, 14] = fn_c - neg_c
            rows.append(F)
            acts += [T.lits[i] for i in idx]
    if k > 0:
        F = np.zeros((1, N_FEATURES))
        F[0, 1] = 1.0                                             # END
        F[0, 3:9] = [fn_b, neg_b, conf_b, lsup(sup_b), sup_b >= min_support, conf_b >= min_conf]
        F[0, 12] = k / max_body
        F[0, 14] = fn_b - neg_b
        rows.append(F)
        acts.append("END")
    else:
        F = np.zeros((1, N_FEATURES))
        F[0, 2] = 1.0                                             # STOP
        F[0, 3] = n_fn / max(1, int(T.y.sum()))                   # share of positives still uncovered
        F[0, 15] = acc
        F[0, 16] = step_frac
        F[0, 17] = n_fn / T.n
        rows.append(F)
        acts.append("STOP")
    return np.concatenate(rows, axis=0), acts


# ---------------------------------------------------------------- model

class RuleGenModel:
    """Scores each candidate token with an MLP of any depth:
        h_0 = x,  h_i = tanh(W_i h_{i-1} + b_i),  s = w_out . h_L + b_out;   policy = softmax(s / T).
    `hidden=(32,)` is one hidden layer; `hidden=(64, 64, 32)` is three."""

    def __init__(self, Ws, bs, w_out, b_out: float = 0.0) -> None:
        self.Ws, self.bs, self.w_out, self.b_out = list(Ws), list(bs), w_out, b_out

    @property
    def layers(self) -> Tuple[int, ...]:
        return tuple(W.shape[0] for W in self.Ws)

    @classmethod
    def init(cls, hidden=(32,), seed: int = 0) -> "RuleGenModel":
        if isinstance(hidden, int):
            hidden = (hidden,)
        rng = np.random.default_rng(seed)
        Ws, bs, d = [], [], N_FEATURES
        for h in hidden:
            Ws.append(rng.normal(0, 1 / math.sqrt(d), (h, d)))
            bs.append(np.zeros(h))
            d = h
        return cls(Ws, bs, rng.normal(0, 1 / math.sqrt(d), d), 0.0)

    def _forward(self, F: np.ndarray):
        Hs = [F]
        for W, b in zip(self.Ws, self.bs):
            Hs.append(np.tanh(Hs[-1] @ W.T + b))
        return Hs, Hs[-1] @ self.w_out + self.b_out

    def scores(self, F: np.ndarray) -> np.ndarray:
        return self._forward(F)[1]

    def probs(self, F: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        s = self.scores(F) / max(temperature, 1e-6)
        s = s - s.max()
        p = np.exp(s)
        return p / p.sum()

    def grad_logp(self, F: np.ndarray, weights: np.ndarray) -> List[np.ndarray]:
        """Gradient of sum_j weights_j * log p_j (weights over candidate rows; temperature 1),
        in the order of params()."""
        Hs, s = self._forward(F)
        p = np.exp(s - s.max()); p /= p.sum()
        ds = weights - weights.sum() * p                          # d/ds of sum_j w_j log p_j
        g_out = Hs[-1].T @ ds                                     # b_out: softmax is shift-invariant
        dH = np.outer(ds, self.w_out)
        gWs, gbs = [], []
        for i in range(len(self.Ws) - 1, -1, -1):
            dZ = dH * (1 - Hs[i + 1] ** 2)
            gWs.append(dZ.T @ Hs[i]); gbs.append(dZ.sum(0))
            dH = dZ @ self.Ws[i]
        gWs.reverse(); gbs.reverse()
        return gWs + gbs + [g_out]

    def params(self) -> List[np.ndarray]:
        return self.Ws + self.bs + [self.w_out]

    @property
    def n_params(self) -> int:
        return sum(p.size for p in self.params())

    def save(self, path: str, meta: Optional[dict] = None) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"n_features": N_FEATURES, "layers": [{"W": W.tolist(), "b": b.tolist()} for W, b in zip(self.Ws, self.bs)],
                       "w_out": self.w_out.tolist(), "b_out": self.b_out, "meta": meta or {}}, f)

    @classmethod
    def load(cls, path: str = DEFAULT_WEIGHTS) -> "RuleGenModel":
        with open(path) as f:
            d = json.load(f)
        if d.get("n_features") != N_FEATURES:
            raise ValueError(f"{path} was trained with {d.get('n_features')} features; this code uses {N_FEATURES}")
        if "layers" not in d:                                     # v1 files: one hidden layer
            return cls([np.array(d["W1"])], [np.array(d["b1"])], np.array(d["w2"]), float(d["b2"]))
        return cls([np.array(l["W"]) for l in d["layers"]], [np.array(l["b"]) for l in d["layers"]],
                   np.array(d["w_out"]), float(d["b_out"]))


# ---------------------------------------------------------------- generator

@dataclass
class LearnedGenerator:
    """The engine's own generator: builds each rule token by token with a trained policy.

    temperature=0 is greedy decoding; >0 samples (use a seed for reproducibility).
    min_support / min_confidence should match the Verifier the engine uses.
    """
    model: Optional[RuleGenModel] = None
    max_body: int = 3
    allow_negation: bool = True
    temperature: float = 0.0
    min_support: int = 5
    min_confidence: float = 0.75
    max_steps: int = 50
    seed: Optional[int] = None
    trace: List[Tuple[np.ndarray, int]] = field(default_factory=list, repr=False)  # (features, chosen row) per token
    _T: Optional[TaskArrays] = field(default=None, init=False, repr=False)
    _data_id: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = RuleGenModel.load()
        self.rng = np.random.default_rng(self.seed)

    def _arrays(self, data: Dataset) -> TaskArrays:
        if self._T is None or self._data_id != id(data):
            self._T, self._data_id = TaskArrays(data, self.allow_negation), id(data)
        return self._T

    def propose(self, ctx: Context) -> Proposal:
        if not ctx.false_negatives:
            return STOP
        T = self._arrays(ctx.data)
        fn_set = {id(e) for e in ctx.false_negatives}
        fn = np.array([id(e) in fn_set for e in ctx.data.examples], dtype=bool)
        fp = len(ctx.false_positives)
        acc = 1 - (int(fn.sum()) + fp) / max(1, T.n)
        taken = set(ctx.rules) | set(ctx.rejected)
        body: List[Literal] = []
        while True:
            F, acts = action_features(T, fn, body, self.max_body, self.min_support, self.min_confidence,
                                      min(1.0, ctx.step / self.max_steps), acc)
            # a rule already accepted or rejected cannot be ended again
            valid = np.array([not (a == "END" and Rule(frozenset(body), ctx.data.target) in taken) for a in acts])
            if not valid.any():
                return STOP
            F, acts = F[valid], [a for a, v in zip(acts, valid) if v]
            if self.temperature <= 0:
                j = int(np.argmax(self.model.scores(F)))
            else:
                j = int(self.rng.choice(len(acts), p=self.model.probs(F, self.temperature)))
            self.trace.append((F, j))
            a = acts[j]
            if a == "STOP":
                return STOP
            if a == "END":
                return Rule(frozenset(body), ctx.data.target)
            body.append(a)
