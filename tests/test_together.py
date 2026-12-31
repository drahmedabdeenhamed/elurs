# SPDX-License-Identifier: MIT
"""'A and B together activate C' is one rule that needs both genes (genrule/bulk.py, literature mode)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.bulk import read_one


def read(s):
    return sorted(r["rule"] for r in read_one(s, "literature")["rules"])


class TestTogether(unittest.TestCase):
    def test_both_genes_are_needed(self):
        for s in ("AKT and MTOR together activate S6K1.",
                  "AKT and MTOR act together to activate S6K1.",
                  "AKT together with MTOR activates S6K1.",
                  "AKT, together with MTOR, activates S6K1.",
                  "S6K1 is activated by AKT and MTOR together.",
                  "S6K1 is activated by AKT together with MTOR.",
                  "Both AKT and MTOR are required to activate S6K1.",
                  "AKT and MTOR are both required to activate S6K1."):
            with self.subTest(s):
                self.assertEqual(read(s), ["AKT & MTOR -> RPS6KB1"])

    def test_the_note_names_the_word(self):
        notes = read_one("AKT and MTOR together activate S6K1.", "literature")["notes"]
        self.assertEqual(len(notes), 1)
        self.assertIn("from 'together'", notes[0])

    def test_three_genes_and_two_targets(self):
        self.assertEqual(read("AKT, MTOR and KRAS together activate S6K1."), ["AKT & KRAS & MTOR -> RPS6KB1"])
        self.assertEqual(read("AKT and MTOR together activate S6K1 and FOXO3."),
                         ["AKT & MTOR -> FOXO3", "AKT & MTOR -> RPS6KB1"])

    def test_without_the_cue_the_rules_stay_apart(self):
        for s in ("AKT and MTOR activate S6K1.",
                  "Together, these results show that AKT and MTOR activate S6K1.",
                  "Together, AKT and MTOR activate S6K1.",
                  "Taken together, AKT and MTOR activate S6K1."):
            with self.subTest(s):
                self.assertEqual(read(s), ["AKT -> RPS6KB1", "MTOR -> RPS6KB1"])

    def test_joint_inhibition_stays_two_rules(self):
        self.assertEqual(read("AKT and MTOR together inhibit FOXO3."), ["~AKT -> FOXO3", "~MTOR -> FOXO3"])

    def test_no_and_rule_from_a_negation_a_loss_or_a_bare_phosphorylation(self):
        self.assertEqual(read("AKT and MTOR together do not activate S6K1."), [])
        self.assertEqual(read("AKT and MTOR together phosphorylate S6K1."), [])
        for s in ("Loss of AKT and MTOR together reduces S6K1 activity.", "Loss of AKT together with MTOR reduces S6K1 activity."):
            with self.subTest(s):
                self.assertFalse([r for r in read(s) if "&" in r])


if __name__ == "__main__":
    unittest.main()
