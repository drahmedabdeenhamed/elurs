# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from genrule import (Engine, SoftmaxGenerator, Verifier, forward_chain, parse_rule, planted, recovery)
from genrule.rules import Literal


class TestRules(unittest.TestCase):
    def test_parse_roundtrip(self):
        r = parse_rule("b & ~c & a -> h")
        self.assertEqual(str(r), "a & b & ~c -> h")
        self.assertIn(Literal("c", False), r.body)

    def test_parse_rejects_bad(self):
        for bad in ["a & b", "a -> ~h", "a & h -> h"]:
            with self.assertRaises(ValueError):
                parse_rule(bad)


class TestReasoner(unittest.TestCase):
    def test_chain_and_trace(self):
        rules = [parse_rule("a & b -> c"), parse_rule("c -> d"), parse_rule("d & ~e -> f")]
        cl = forward_chain({"a", "b"}, rules)
        self.assertEqual(cl.facts, frozenset({"a", "b", "c", "d", "f"}))
        self.assertEqual(cl.explain("f")[-1], "d & ~e -> f")
        self.assertNotIn("f", forward_chain({"a", "b", "e"}, rules).facts)


class TestLoop(unittest.TestCase):
    def test_greedy_recovers_noiseless_planted_rules(self):
        data, hidden = planted(n_atoms=10, n_rules=3, max_body=2, n_examples=500, noise=0.0, seed=3)
        res = Engine(SoftmaxGenerator(max_body=2, allow_negation=False), Verifier(min_support=5, min_confidence=0.9)).run(data)
        m = recovery(res.rules, hidden)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(m["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
