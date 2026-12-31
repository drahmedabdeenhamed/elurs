# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.chat import Session
from genrule.literature import (Interaction, Node, check, extract, judge, mentions, node_from_label,
                                nodes_from_model_json, sign_graph, split_sentences)
from genrule.rules import parse_rule

HERE = os.path.dirname(__file__)
MODEL = os.path.join(HERE, "..", "training", "zanudo", "extracted", "BreastCancerModel_ZanudoEtAl2020.json")

AKT = Node("AKT", ["AKT", "protein kinase B"])
FOXO3 = Node("FOXO3", ["FOXO3", "FOXO3a"])
ERK = Node("MAPK", ["MAPK", "ERK", "ERK1/2"])


class TestMentions(unittest.TestCase):
    def test_synonyms_and_case(self):
        self.assertTrue(mentions("Protein kinase B was active.", AKT))
        self.assertTrue(mentions("p-ERK1/2 levels rose", ERK))
        self.assertFalse(mentions("AKTX is unrelated", AKT))

    def test_label_names(self):
        n = node_from_label("RAS", "Ras, KRAS")
        self.assertIn("Ras", n.names)
        self.assertTrue(mentions("Ras signals", n))

    def test_split_after_citation(self):
        parts = split_sentences("AKT is active.[12] ERK is not. Fig. 2 shows it.")
        self.assertEqual(len(parts), 3)
        self.assertTrue(parts[2].startswith("Fig. 2"))


class TestJudge(unittest.TestCase):
    def yes(self, text, a, b, effect=None):
        j = judge(text, a, b)
        self.assertEqual(j.q1, "Yes", text)
        if effect:
            self.assertEqual(j.effect, effect, text)
        return j

    def test_active(self):
        self.yes("AKT phosphorylates and inhibits FOXO3.", AKT, FOXO3, "inhibits")

    def test_passive(self):
        self.yes("FOXO3 is inhibited by AKT.", AKT, FOXO3, "inhibits")

    def test_nominal(self):
        self.yes("Inhibition of FOXO3 by AKT keeps cells alive.", AKT, FOXO3, "inhibits")

    def test_amount(self):
        j = self.yes("ERK activation decreases FOXO3 levels.", ERK, FOXO3)
        self.assertEqual(j.q2, "decreases")

    def test_no_link(self):
        self.assertEqual(judge("AKT and FOXO3 were both measured.", AKT, FOXO3).q1, "No")

    def test_negated(self):
        self.assertEqual(judge("AKT did not inhibit FOXO3.", AKT, FOXO3).q1, "No")


class TestCheck(unittest.TestCase):
    rules = [parse_rule(r, allow_self=True) for r in ("~AKT -> FOXO3", "~AKT -> TSC", "~TSC -> mTORC1")]

    def test_direct_and_path(self):
        g = sign_graph(self.rules)
        self.assertEqual(check(Interaction("AKT", "FOXO3", "inhibits", "", "", ""), g),
                         "supported by model (direct rule)")
        self.assertEqual(check(Interaction("AKT", "mTORC1", "activates", "", "", ""), g),
                         "supported by model (via TSC)")
        self.assertTrue(check(Interaction("AKT", "FOXO3", "activates", "", "", ""), g).startswith("opposite sign"))
        self.assertEqual(check(Interaction("FOXO3", "AKT", "activates", "", "", ""), g), "not in model")


@unittest.skipUnless(os.path.exists(MODEL), "Zanudo model export not present")
class TestModel(unittest.TestCase):
    def test_extract_with_model(self):
        nodes, rules = nodes_from_model_json(MODEL)
        found = extract("AKT phosphorylates and inhibits FOXO3. Palbociclib inhibits CDK4/6.", nodes)
        pairs = {(i.a, i.effect, i.b) for i in found}
        self.assertIn(("AKT", "inhibits", "FOXO3"), pairs)
        self.assertIn(("Palbociclib", "inhibits", "CDK46"), pairs)
        g = sign_graph(rules)
        self.assertTrue(all(check(i, g).startswith("supported") for i in found))

    def test_chat(self):
        s = Session()
        self.assertIn("rule: ~AKT -> FOXO3", s.handle("evidence: AKT inhibits FOXO3"))   # works without a model
        self.assertIn("Model loaded", s.handle(f"use model {MODEL}"))
        out = s.handle("evidence: AKT inhibits FOXO3.")
        self.assertIn("AKT ⊣ FOXO3", out)
        self.assertIn("supported by model", out)


LEX = os.path.join(HERE, "..", "genrule", "lexicon", "hgnc.json")


@unittest.skipUnless(os.path.exists(LEX), "HGNC lexicon not built")
class TestHGNCReader(unittest.TestCase):
    def ev(self, text):
        return Session().handle("evidence: " + text)

    def test_names(self):
        from genrule.lexicon import find
        got = {i for i, *_ in find("mTORC1 phosphorylates S6K1 and p-Akt1 binds GSK3beta in CDK4/6 cells")}
        self.assertEqual(got, {"mTORC1", "RPS6KB1", "AKT1", "GSK3B", "CDK4/6"})
        self.assertEqual(find("The cells were treated and the protein was able to bind"), [])

    def test_sentences(self):
        self.assertIn("rule: ~PTEN -> AKT", self.ev("Loss of PTEN results in constitutive activation of AKT."))
        out = self.ev("Estrogen receptor signaling induces cyclin D1 expression, which drives CDK4/6 activity.")
        self.assertIn("rule: ESR1 -> CCND1", out)
        self.assertIn("rule: CCND1 -> CDK4_6", out)
        self.assertNotIn("ESR1 -> CDK4_6", out)
        self.assertIn("rule: mTORC1 -> RPS6KB1", self.ev("mTORC1 phosphorylates S6K1, promoting protein synthesis."))
        self.assertIn("No interaction", self.ev("PI3K inhibition did not affect ERK phosphorylation."))
        self.assertIn("rule: KRAS -> ERK", self.ev("Knockdown of KRAS reduced ERK phosphorylation."))

    def test_add(self):
        s = Session()
        s.handle("evidence: Loss of PTEN results in constitutive activation of AKT.")
        self.assertIn("Rule 1 added", s.handle("add all"))
        self.assertEqual(len(s.rules), 1)


if __name__ == "__main__":
    unittest.main()
