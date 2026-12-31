# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.chat import Session
from genrule.cnl import CNLError, parse_cnl_rule, parse_literal

HERE = os.path.dirname(__file__)


class TestCNL(unittest.TestCase):
    def test_literals(self):
        self.assertEqual(str(parse_literal("IL6 is high")), "IL6_high")
        self.assertEqual(str(parse_literal("CRP is not high")), "~CRP_high")
        self.assertEqual(str(parse_literal("not Fever_present")), "~Fever_present")
        self.assertEqual(str(parse_literal("days are short")), "days_short")
        self.assertEqual(str(parse_literal("days are not short")), "~days_short")

    def test_rule_forms_agree(self):
        a = parse_cnl_rule("if IL6 is high and CRP is high then phase is acute")
        b = parse_cnl_rule("IL6_high & CRP_high -> phase_acute")
        self.assertEqual(a, b)

    def test_rejects_negative_head(self):
        with self.assertRaises(CNLError):
            parse_cnl_rule("if a then b is not high")


class TestSession(unittest.TestCase):
    def test_fact_rule_why_whatif(self):
        s = Session()
        s.handle("rule: if IL6 is high and CRP is high then phase is acute")
        out = s.handle("fact: IL6 is high, CRP is high")
        self.assertIn("phase_acute", out)
        why = s.handle("why phase is acute?")
        self.assertIn("CRP_high & IL6_high -> phase_acute", why)
        wi = s.handle("what if CRP is not high?")
        self.assertIn("no longer concluded: phase_acute", wi)
        self.assertIn("CRP_high", s.facts)  # what-if is not saved

    def test_negation_guard(self):
        s = Session()
        s.handle("rule: a -> b")
        self.assertIn("Rejected", s.handle("rule: if not b then c"))

    def test_why_suggests_by_meaningful_words(self):
        s = Session()
        s.handle(f"load {os.path.join(HERE, '..', 'examples', 'sun_day_seasons.rules')}")
        s.handle("fact: month is december, hemisphere is north")
        self.assertIn("season_winter -> days_short", s.handle("why days are short?"))
        out = s.handle("why is it winter?")
        self.assertIn("Did you mean: season_winter?", out)

    def test_why_known_but_not_derived(self):
        s = Session()
        s.handle("Fever or high CRP leads to inflammation unless the patient is on steroids.")
        s.handle("fact: CRP is high, patient is on steroids")
        out = s.handle("why inflammation?")
        self.assertTrue(out.startswith("inflammation does not follow"))
        self.assertNotIn("Did you mean", out)
        self.assertEqual(s.pending, [])

    def test_pasted_prompt_is_ignored(self):
        s = Session()
        self.assertIn("patient_on_steroids", s.handle("elur> elur> fact: patient is on steroids"))
        self.assertIn("Facts: none", s.handle("elur>fact: patient is not on steroids"))
        self.assertEqual(s.handle("elur>"), "")

    def test_learn(self):
        s = Session()
        out = s.handle(f"learn rules for phase_acute from {os.path.join(HERE, '..', 'examples', 'synthetic_biomarkers.csv')}")
        self.assertIn("CRP_high & IL6_high -> phase_acute", "\n".join(str(r) for r in s.rules))
        self.assertIn("Ferritin_high & Fever_present -> phase_acute", "\n".join(str(r) for r in s.rules))


if __name__ == "__main__":
    unittest.main()
