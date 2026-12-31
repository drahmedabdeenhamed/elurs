# SPDX-License-Identifier: MIT
"""examples/score_reader.py counts an AND rule as one link per gene. Made-up sentences only, no SIGNOR file is opened."""
import os, sys, unittest
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "examples")]
import score_reader as S
from genrule.bulk import read_one


def read(sentence):
    return {x for r in read_one(sentence, "literature")["rules"] for x in S.links(r["rule"])}


class TestLinks(unittest.TestCase):
    def test_a_rule_with_one_gene_is_scored_as_before(self):
        for rule in ("AKT -> RPS6KB1", "~MDM2 -> TP53"):
            with self.subTest(rule):
                self.assertEqual(S.links(rule), {S.arrow(rule)})

    def test_an_and_rule_gives_one_link_per_gene(self):
        self.assertEqual(S.links("AKT & MTOR -> RPS6KB1"), {("AKT", "RPS6KB1", True), ("MTOR", "RPS6KB1", True)})
        self.assertEqual(S.links("AKT & KRAS & MTOR -> RPS6KB1"),
                         {("AKT", "RPS6KB1", True), ("KRAS", "RPS6KB1", True), ("MTOR", "RPS6KB1", True)})

    def test_each_gene_keeps_its_own_sign(self):
        self.assertEqual(S.links("AKT & ~PTEN -> RPS6KB1"), {("AKT", "RPS6KB1", True), ("PTEN", "RPS6KB1", False)})

    def test_together_scores_the_same_as_without_it(self):
        expected = [S.arrow("AKT -> RPS6KB1"), S.arrow("MTOR -> RPS6KB1")]
        joint, apart = read("AKT and MTOR together activate S6K1."), read("AKT and MTOR activate S6K1.")
        self.assertEqual(joint, apart)
        c = S.score_item(expected, joint)
        self.assertEqual((c["correct"], c["missed"], c["read"], c["read_ok"]), (2, 0, 2, 2))


if __name__ == "__main__":
    unittest.main()
