# SPDX-License-Identifier: MIT
import itertools, json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.rules import parse_rule
from genrule.sbml import apply_names, dnf, english, evaluate, minimize, read_sbml, verify, write_outputs

HERE = os.path.dirname(__file__)
ZANUDO = os.path.join(HERE, "..", "training", "zanudo")


def eq(v, k):
    return f"<apply><eq/><ci> {v} </ci><cn type='integer'> {k} </cn></apply>"


def transition(out, inputs, math, default=0, level=1):
    ins = "".join(f'<qual:input qual:qualitativeSpecies="{i}" qual:sign="positive"/>' for i in inputs)
    ft = (f'<qual:functionTerm qual:resultLevel="{level}"><math xmlns="http://www.w3.org/1998/Math/MathML">{math}</math></qual:functionTerm>'
          if math else "")
    return (f'<qual:transition qual:id="tr_{out}"><qual:listOfInputs>{ins}</qual:listOfInputs>'
            f'<qual:listOfOutputs><qual:output qual:qualitativeSpecies="{out}" qual:transitionEffect="assignmentLevel"/></qual:listOfOutputs>'
            f'<qual:listOfFunctionTerms><qual:defaultTerm qual:resultLevel="{default}"/>{ft}</qual:listOfFunctionTerms></qual:transition>')


def sbml(species, transitions):
    sp = "".join(f'<qual:qualitativeSpecies qual:id="{s}" qual:maxLevel="1" qual:constant="false"/>' for s in species)
    return ('<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" '
            'xmlns:qual="http://www.sbml.org/sbml/level3/version1/qual/version1" level="3" version="1">'
            f'<model id="toy"><qual:listOfQualitativeSpecies>{sp}</qual:listOfQualitativeSpecies>'
            f'<qual:listOfTransitions>{"".join(transitions)}</qual:listOfTransitions></model></sbml>')


TOY = sbml(["A", "A_2", "B", "Drug", "C", "K"], [
    transition("A", ["A", "A_2"], f"<apply><or/><apply><and/>{eq('A', 0)}{eq('A_2', 1)}</apply>{eq('A', 1)}</apply>"),
    transition("A_2", ["A"], eq("A", 1)),
    transition("Drug", ["Drug"], eq("Drug", 1)),                                  # input (self-loop)
    transition("B", ["A", "Drug"], f"<apply><and/>{eq('A', 1)}{eq('Drug', 0)}</apply>"),
    transition("C", ["B"], eq("B", 1), default=1, level=0),                         # default ON, OFF when B
    transition("K", [], None, default=1),                                         # constant ON
])


class TestSBML(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "toy.sbml")
        open(self.path, "w").write(TOY)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_and_extract(self):
        m = read_sbml(self.path)
        rules = {n: sorted(str(r) for r in m.nodes[n].rules) for n in m.nodes}
        self.assertEqual(rules["A"], ["A -> A", "A_2 -> A"])        # (~A & A_2) | A  ==  A | A_2
        self.assertEqual(rules["B"], ["A & ~Drug -> B"])
        self.assertEqual(rules["C"], ["~B -> C"])
        self.assertEqual(m.nodes["Drug"].kind, "input")
        self.assertEqual((m.nodes["K"].kind, m.nodes["K"].constant_value), ("constant", True))
        self.assertEqual(verify(m), [])

    def test_as_written_keeps_dnf(self):
        m = read_sbml(self.path, minimal=False)
        self.assertEqual(sorted(str(r) for r in m.nodes["A"].rules), ["A -> A", "~A & A_2 -> A"])

    def test_names_and_outputs(self):
        g = os.path.join(self.tmp.name, "g.json")
        json.dump({"nodes": [{"id": "A", "match_terms": ["alpha"], "facets": {"entity": "family: A1, A2", "role": "model"}},
                             {"id": "A_2", "facets": {"entity": "inherits A"}},
                             {"id": "Drug", "facets": {"entity": "Drugamab", "role": "drug"}}]}, open(g, "w"))
        m = read_sbml(self.path)
        apply_names(m, g)
        self.assertEqual(m.nodes["A_2"].name, "A family (A1, A2) (level 2)")
        self.assertIn("drugamab is absent", english(m, m.nodes["B"]))
        paths = write_outputs(m, self.tmp.name)
        lines = [l for l in open(paths["rules"]) if l.strip() and not l.startswith("#")]
        self.assertTrue(all(parse_rule(l, allow_self=True) for l in lines if not l.startswith("TRUE")))

    def test_minimize_is_equivalent(self):
        terms = dnf(("or", [("and", [("lit", "x", True), ("lit", "y", True)]),
                            ("and", [("lit", "x", True), ("lit", "y", False)]),
                            ("and", [("lit", "x", False), ("lit", "z", True)])]))
        small = minimize(terms)
        self.assertEqual(sorted(map(sorted, small)), [[("x", True)], [("z", True)]])

    @unittest.skipUnless(os.path.exists(os.path.join(ZANUDO, "BreastCancerModel_ZanudoEtAl2020.sbml")), "Zanudo model not present")
    def test_zanudo_model(self):
        m = read_sbml(os.path.join(ZANUDO, "BreastCancerModel_ZanudoEtAl2020.sbml"))
        self.assertEqual(len(m.nodes), 100)
        self.assertEqual(verify(m), [])
        self.assertEqual(sorted(str(r) for r in m.nodes["cycE_CDK2"].rules), ["cycE_CDK2_T & ~p21_p27 -> cycE_CDK2"])


if __name__ == "__main__":
    unittest.main()
