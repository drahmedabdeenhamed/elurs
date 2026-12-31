# SPDX-License-Identifier: MIT
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from genrule import logicbench as lb
from genrule.bnet import from_bnd, load_folder
from genrule.indra import grade, names_for, verdict
from genrule.signor import Signor
from genrule.translate import LLMTranslator, PatternTranslator, make, to_arrow

BND = """
Node A { logic = (A); rate_up = @logic ? $u_A : 0; rate_down = @logic ? 0 : $d_A; }
Node B { logic = 1; rate_up = @logic ? $u_B : 0; rate_down = @logic ? 0 : $d_B; }
node C { logic = (A&!B)|(D&!B); rate_up = @logic ? $u_C : 0; rate_down = 0; }
Node D { logic = A & B; rate_up = 1; rate_down = 0; }
"""
T, F = True, False


class TestBnd(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "m.bnd")
        with open(self.p, "w") as f:
            f.write(BND)

    def test_read(self):
        net, names = from_bnd(self.p)
        self.assertEqual(names, ["A", "B", "C", "D"])
        self.assertIsNone(net.dnf[0])
        self.assertIsNone(net.dnf[1])
        self.assertEqual(sorted(net.dnf[2]), [[(0, T), (1, F)], [(1, F), (3, T)]])
        self.assertEqual(lb.bench_targets(net), [2, 3])

    def test_reserved_format_never_enters_training(self):
        self.assertEqual(load_folder(self.d), ([], []))


class TestLogic(unittest.TestCase):
    def test_compare(self):
        a_or_b, a_and_b = [[(0, T)], [(1, T)]], [[(0, T), (1, T)]]
        self.assertEqual(lb.compare(a_or_b, a_or_b)["exact"], 1)
        self.assertEqual(lb.compare(a_and_b, a_or_b), {"exact": 0.0, "balanced": (1 / 3 + 1) / 2})
        # same function written differently
        self.assertEqual(lb.compare([[(0, T)], [(0, F), (1, T)]], a_or_b)["exact"], 1)
        # an extra regulator makes it a different function
        self.assertEqual(lb.compare([[(0, T)], [(1, T), (2, T)]], a_or_b)["exact"], 0)
        self.assertEqual(lb.compare([], a_or_b)["exact"], 0)

    def test_convention(self):
        self.assertEqual(lb.convention({0: T, 1: T, 2: F}), [[(0, T), (2, F)], [(1, T), (2, F)]])
        self.assertEqual(lb.convention({2: F, 3: F}), [[(2, F), (3, F)]])

    def test_generators_recover_a_rule_and_respect_signs(self):
        import random
        truth = [[(4, T), (7, F)]]
        X = np.random.default_rng(0).random((300, 9)) < 0.5
        y = lb.evaluate_dnf(truth, {a: X[:, a] for a in range(9)}, 300)
        model = lb.RuleGenModel.load()
        for m in ("learned", "greedy"):
            for sg in (None, {4: T, 7: F, 2: F}):
                found = lb.generate(m, X, y, [2, 4, 7], sg, random.Random(0), model)
                self.assertEqual(lb.compare(found, truth)["exact"], 1, (m, sg, found))
        self.assertEqual(lb.compare(lb.table(X, y, [2, 4, 7], None), truth)["exact"], 1)


class TestIndra(unittest.TestCase):
    def test_same_paper_is_left_out(self):
        ans = [{"stmts": [{"type": "Activation", "pmids": ["1", "1"]}]}]
        self.assertEqual(verdict(ans, "1")["state"], "not found")
        self.assertEqual(verdict(ans, "2")["sign"], True)

    def test_error_is_not_not_found(self):
        self.assertEqual(verdict([{"error": "x"}, {"stmts": []}])["state"], "error")
        self.assertEqual(grade(True, verdict([{"error": "x"}])), "error")

    def test_sign_and_undirected(self):
        s = lambda t, n: {"type": t, "pmids": [str(i) for i in range(n)]}
        self.assertEqual(verdict([{"stmts": [s("Complex", 9)]}])["state"], "not found")
        self.assertIsNone(verdict([{"stmts": [s("Activation", 5), s("Inhibition", 5)]}])["sign"])
        v = verdict([{"stmts": [s("Activation", 2), s("DecreaseAmount", 8)]}])
        self.assertEqual((grade(False, v), grade(True, v), grade(None, v)), ("supported", "opposite sign", "found, sign not comparable"))

    def test_names(self):
        self.assertEqual(names_for("PDK1_pm", "PDK1, PDPK1, x"), ["PDPK1"])
        self.assertEqual(names_for("PTEN_T_2", "PTEN mRNA, PTEN transcript, PTEN gene expression"), ["PTEN"])
        self.assertIn("AKT", names_for("AKT", "AKT, AKT1, x"))


class TestSignor(unittest.TestCase):
    def test_votes(self):
        p = os.path.join(tempfile.mkdtemp(), "s.tsv")
        with open(p, "w") as f:
            f.write("ENTITYA\tENTITYB\tEFFECT\nAKT\tFOXO3\tdown-regulates activity\nAKT1\tFOXO3\tdown-regulates\n"
                    "ERK1/2\tMYC\tup-regulates\nMAPK1\tMYC\tdown-regulates\nA\tB\tunknown\nCyclinD1/CDK4\tRB1\tdown-regulates\n")
        s = Signor(p)
        self.assertEqual(s.verdict(["AKT", "AKT1"], ["FOXO3"]), {"state": "found", "sign": False, "pos": 0, "neg": 2})
        self.assertEqual((s.verdict(["ERK", "MAPK1"], ["MYC"])["state"], s.verdict(["ERK", "MAPK1"], ["MYC"])["sign"]), ("found", None))
        self.assertEqual(s.verdict(["A"], ["B"])["state"], "not found")
        self.assertEqual(s.verdict(["CCND1", "CDK4"], ["RB1"])["sign"], False)
        self.assertEqual(s.verdict(["CCND1"], ["RB1"])["state"], "not found")


class TestTranslate(unittest.TestCase):
    ROW = ("AKT phosphorylates and inhibits FOXO3.", "AKT", "AKT, AKT1", "FOXO3", "FOXO3")

    def test_pattern(self):
        a = PatternTranslator().translate(*self.ROW)
        self.assertEqual((a.link, a.sign), (True, False))

    def test_llm_answer_and_failure(self):
        class Good:
            def complete(self, system, prompt, schema):
                self.prompt = prompt
                return {"link": "yes", "effect": "inhibits", "amount": "not stated", "quote": "inhibits FOXO3"}

        class Bad:
            def complete(self, *a):
                raise RuntimeError("down")
        self.assertIs(LLMTranslator("t", Good()).translate(*self.ROW).sign, False)
        self.assertIn("down", LLMTranslator("t", Bad()).translate(*self.ROW).error)
        for name, model, think in (("ollama:qwen3:8b:think", "qwen3:8b", True), ("ollama:qwen3:8b:nothink", "qwen3:8b", False),
                                   ("ollama:gemma2:9b", "gemma2:9b", None)):
            b = make(name).backend
            self.assertEqual((b.model, b.think), (model, think))
        with self.assertRaises(ValueError):
            to_arrow({"link": "maybe"})


if __name__ == "__main__":
    unittest.main()
