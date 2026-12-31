# SPDX-License-Identifier: MIT
"""The chat command 'learn rules for GENE from FILE using REGULATORS' (genrule.tablelearn, genrule.nestedlearn)."""
import itertools, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.chat import Session


class TestLearnTable(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def csv(self, cols, rule, repeat=10, skip=(), name="data.csv", encoding="utf-8"):
        """A file with every on/off combination of `cols` except those in `skip`; the last column is `rule` of them."""
        path = os.path.join(self.dir.name, name)
        with open(path, "w", encoding=encoding) as f:
            f.write("sample," + ",".join(cols) + "\n")
            for bits in itertools.product((0, 1), repeat=len(cols) - 1):
                if bits not in skip:
                    f.write(("s1," + ",".join(map(str, bits)) + f",{int(rule(*bits))}\n") * repeat)
        return path

    def rules(self, s):
        return sorted(str(r) for r in s.rules)

    def test_activator_and_inhibitor(self):
        p = self.csv(["TP53", "BCL2", "BAX"], lambda a, b: a and not b)
        s = Session()
        out = s.handle(f"learn rules for BAX from {p} using TP53, not BCL2")
        self.assertEqual({(l.atom, l.positive) for l in s.rules[0].body}, {("TP53", True), ("BCL2", False)})
        self.assertEqual(len(s.rules), 1)
        self.assertIn("applies to 10 rows, right on 100% of them", out)
        self.assertIn("All 4 on/off combinations were seen", out)
        self.assertIn("BAX", s.handle("fact: TP53"))
        self.assertIn("with known regulators", s.handle("why BAX?") + s.handle("1") + s.handle("why BAX?") + s.handle("2"))

    def test_and_or(self):
        p = self.csv(["A1", "B1", "C1", "Y1"], lambda a, b, c: (a and b) or c)
        s = Session()
        s.handle(f"learn rules for Y1 from {p} using A1, B1 and C1")
        self.assertEqual(self.rules(s), ["A1 & B1 -> Y1", "C1 -> Y1"])

    def test_unseen_combination_is_marked(self):
        p = self.csv(["A1", "B1", "Y1"], lambda a, b: a or b, skip=[(1, 1)])
        out = Session().handle(f"learn rules for Y1 from {p} using A1, B1")
        self.assertIn("partly a guess", out)
        self.assertIn("1 of 4 on/off combinations never appear", out)

    def test_limits_and_wrong_input(self):
        regs = [f"{c}1" for c in "ABCDEFGHIJK"]
        cols = regs + ["Y1"]
        p = self.csv(cols, lambda *x: x[0], repeat=1)
        s = Session()
        for using, says in (("A1", "you gave 1"), (", ".join(regs), "you gave 11"), ("A1, not A1", "listed twice"),
                            ("A1, Y1", "own regulator"), ("A1, Q9", "no column 'Q9'")):
            self.assertIn(says, s.handle(f"learn rules for Y1 from {p} using {using}"))
        self.assertIn("No such file", s.handle("learn rules for Y1 from missing.csv using A1, B1"))
        self.assertEqual(s.rules, [])

    def test_nested_rule_for_5_regulators(self):
        cols = ["A1", "B1", "C1", "D1", "E1", "Y1"]
        p = self.csv(cols, lambda a, b, c, d, e: not e and (a or (b and c and d)))
        s = Session()
        out = s.handle(f"learn rules for Y1 from {p} using A1, B1, C1, D1, not E1")
        self.assertEqual({frozenset((l.atom, l.positive) for l in r.body) for r in s.rules},
                         {frozenset({("A1", True), ("E1", False)}),
                          frozenset({("B1", True), ("C1", True), ("D1", True), ("E1", False)})})
        self.assertIn("Often not exact", out)
        self.assertIn("the first match decides: if E1 is on: OFF; if A1 is on: ON; ", out)
        self.assertIn("All 32 on/off combinations were seen", out)
        s.handle("fact: A1")
        self.assertIn("often not exact", s.handle("why Y1?") + s.handle("1") + s.handle("why Y1?") + s.handle("2"))

    def test_nested_rule_with_an_unseen_combination(self):
        cols = ["A1", "B1", "C1", "D1", "E1", "Y1"]
        p = self.csv(cols, lambda a, b, c, d, e: not e and (a or (b and c and d)), skip=[(1, 1, 1, 1, 1)])
        out = Session().handle(f"learn rules for Y1 from {p} using A1, B1, C1, D1, not E1")
        self.assertIn("1 of 32 on/off combinations never appear in the data. For those the nested rule is a prediction.", out)

    def test_no_warning_for_the_table(self):
        p = self.csv(["A1", "B1", "C1", "D1", "Y1"], lambda a, b, c, d: a and b and c and d)
        self.assertNotIn("ften not exact", Session().handle(f"learn rules for Y1 from {p} using A1, B1, C1, D1"))

    def test_all_or_nothing(self):
        p = self.csv(["A1", "B1", "C1", "Y1"], lambda a, b, c: a or (c and not b))
        s = Session()
        s.handle("rule: Z1 -> B1")                       # B1 is concluded, so 'not B1' is not allowed
        out = s.handle(f"learn rules for Y1 from {p} using A1, not B1, C1")
        self.assertIn("None of these rules were added", out)
        self.assertIn("if A1 then Y1", out)
        self.assertEqual(self.rules(s), ["Z1 -> B1"])

    def test_other_rules_for_the_gene(self):
        p = self.csv(["A1", "B1", "Y1"], lambda a, b: a and b)
        s = Session()
        cmd = f"learn rules for Y1 from {p} using A1, B1"
        s.handle(cmd)
        self.assertIn("Already known", s.handle(cmd))
        self.assertEqual(len(s.rules), 1)
        s.handle("rule: Q1 -> Y1")
        self.assertIn("already has other rules for Y1", s.handle(cmd))
        self.assertEqual(len(s.rules), 2)

    def test_always_on_or_off(self):
        for value, word in ((1, "on"), (0, "off")):
            p = self.csv(["A1", "B1", "Y1"], lambda a, b: value)
            s = Session()
            self.assertIn(f"comes out {word} for every", s.handle(f"learn rules for Y1 from {p} using A1, B1"))
            self.assertEqual(s.rules, [])

    def test_regulator_used_against_its_sign(self):
        p = self.csv(["A1", "B1", "Y1"], lambda a, b: a and not b)
        self.assertIn("you gave B1 as an activator", Session().handle(f"learn rules for Y1 from {p} using A1, B1"))

    def test_file_names_and_column_names(self):
        p = self.csv(["IL-6", "crp", "Y1"], lambda a, b: a and not b, name="my data.csv", encoding="utf-8-sig")
        s = Session()
        s.handle(f'learn rules for Y1 from "{p}" using IL-6, not CRP')
        self.assertEqual(len(s.rules), 1)
        self.assertEqual({(l.atom, l.positive) for l in s.rules[0].body}, {("IL_6", True), ("crp", False)})


if __name__ == "__main__":
    unittest.main()
