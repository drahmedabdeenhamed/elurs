# SPDX-License-Identifier: MIT
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.chat import Session
from genrule.cnl import CNLError
from genrule.sentences import rules_from_text


def R(text, known=()):
    return [str(r) for r in rules_from_text(text, known)]


class TestSentences(unittest.TestCase):
    def test_connectives(self):
        cases = {
            "If it rains, the grass is wet.": ["it_rains -> grass_wet"],
            "The grass is wet when it rains.": ["it_rains -> grass_wet"],
            "if IL6 is high and CRP is high then phase is acute": ["CRP_high & IL6_high -> phase_acute"],
            "Every mammal is warm-blooded.": ["mammal -> warm_blooded"],
            "The alarm sounds only if there is smoke.": ["alarm_sounds -> smoke"],
            "Inflammation, because of fever": ["fever -> inflammation"],
            "Fever and cough, so flu": ["cough & fever -> flu"],
            "High IL6 together with high CRP points to the acute phase": ["CRP_high & IL6_high -> phase_acute"],
        }
        for text, want in cases.items():
            self.assertEqual(R(text), want, text)

    def test_or_and_split_into_several_rules(self):
        self.assertEqual(R("Fever or high CRP leads to inflammation."),
                         ["fever -> inflammation", "CRP_high -> inflammation"])
        self.assertEqual(R("Smoking causes cough and fatigue."), ["smoking -> cough", "smoking -> fatigue"])

    def test_negation_and_unless(self):
        self.assertEqual(R("Both fever and cough indicate flu unless the patient is vaccinated."),
                         ["cough & fever & ~patient_vaccinated -> flu"])
        self.assertEqual(R("If fever unless vaccinated then flu"), ["fever & ~vaccinated -> flu"])
        self.assertEqual(R("Fever without a rash suggests flu"), ["fever & ~rash -> flu"])

    def test_paragraph_and_word_order(self):
        self.assertEqual(R("If it rains, the grass is wet. Wet grass makes the ground slippery"),
                         ["it_rains -> grass_wet", "grass_wet -> ground_slippery"])

    def test_refusals(self):
        for bad in ["No fever means no infection", "Fever leads to flu or cold", "the sky is blue"]:
            with self.assertRaises(CNLError, msg=bad):
                rules_from_text(bad)


class TestChatSentences(unittest.TestCase):
    def test_plain_sentence_in_chat(self):
        s = Session()
        out = s.handle("Fever or high CRP leads to inflammation unless the patient is on steroids.")
        self.assertIn("Rule 2 added", out)
        s.handle("Inflammation together with high ferritin means the acute phase")
        s.handle("fact: fever, ferritin is high")
        self.assertIn("phase_acute", s.handle("show conclusions"))

    def test_plain_phrase_is_not_shown_with_is(self):
        for text, want in {
            "If storm then muddy boots.": "if storm then muddy boots",
            "If it snows then the road is slick.": "if it snows then road is slick",
            "Every robin is warm-blooded.": "if robin then warm blooded",
        }.items():
            self.assertTrue(Session().handle(text).endswith(want), text)

    def test_read_file(self):
        s = Session()
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("# notes\nIf it rains, the grass is wet.\nThe sky is blue.\nWet grass makes the ground slippery.\n")
        out = s.handle(f"read {f.name}")
        os.unlink(f.name)
        self.assertIn("Read 2 rules", out)
        self.assertIn("skipped", out)


if __name__ == "__main__":
    unittest.main()
