# SPDX-License-Identifier: MIT
import os, random, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.bnet import from_bnet, from_ginml, from_sbml, gate, load_folder, logic_task, qm, read_cnet, stats

# node 1 = input; node 2 = 1 AND NOT 3; node 3 = 1 OR 2; node 4 = self-loop with 1
CNET = """.v 4
.l 1 a
.l 2 b
.l 3 c
.l 4 d
.n 1 0

.n 2 2 1 3
11 0
10 1
01 0
00 0

.n 3 2 1 2
11 1
10 1
01 1
00 0

.n 4 2 4 1
11 1
10 1
01 1
00 0
"""


class TestBnet(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        with open(os.path.join(self.dir, "toy.cnet"), "w") as f:
            f.write(CNET)
        with open(os.path.join(self.dir, "Breast toy.txt"), "w") as f:
            f.write(CNET)

    def test_dnf_and_gates(self):
        net = read_cnet(os.path.join(self.dir, "toy.cnet"))
        self.assertIsNone(net.dnf[0])
        self.assertEqual(net.dnf[1], [[(0, True), (2, False)]])
        self.assertEqual(gate(net.dnf[1]), "AND")
        self.assertEqual(sorted(net.dnf[2]), [[(0, True)], [(1, True)]])
        self.assertEqual(gate(net.dnf[2]), "OR")
        self.assertEqual(stats([net])["feedback_loops"], 1)

    def test_qm_xor(self):
        self.assertEqual(sorted(qm([1, 2], 2)), [(1, 0), (2, 0)])          # xor has no merges

    def test_exclude_and_task(self):
        nets, dropped = load_folder(self.dir, ["breast"])
        self.assertEqual(dropped, ["Breast toy.txt"])
        t = logic_task(nets, random.Random(0), n_examples=100)
        self.assertTrue(all(l.atom != "y" for r in t.hidden for l in r.body))
        self.assertTrue(all(l.atom in t.train.atoms for r in t.hidden for l in r.body))

    def test_multilevel_sbml(self):
        # X has levels 0..2: X = 2 when A and B, X = 1 when A only; Y = 1 when X >= 2
        cmp_ = lambda op, v, k: f"<apply><{op}/><ci>{v}</ci><cn type='integer'>{k}</cn></apply>"
        sp = "".join(f'<qual:qualitativeSpecies qual:id="{s}" qual:maxLevel="{m}" qual:constant="false"/>'
                     for s, m in (("A", 1), ("B", 1), ("X", 2), ("Y", 1)))
        def tr(out, terms):
            fts = "".join(f'<qual:functionTerm qual:resultLevel="{r}"><math xmlns="http://www.w3.org/1998/Math/MathML">{m}</math></qual:functionTerm>'
                          for r, m in terms)
            return (f'<qual:transition qual:id="t{out}"><qual:listOfOutputs><qual:output qual:qualitativeSpecies="{out}" '
                    f'qual:transitionEffect="assignmentLevel"/></qual:listOfOutputs><qual:listOfFunctionTerms>'
                    f'<qual:defaultTerm qual:resultLevel="0"/>{fts}</qual:listOfFunctionTerms></qual:transition>')
        x_terms = [(2, f"<apply><and/>{cmp_('eq', 'A', 1)}{cmp_('eq', 'B', 1)}</apply>"),
                   (1, f"<apply><and/>{cmp_('eq', 'A', 1)}{cmp_('eq', 'B', 0)}</apply>")]
        doc = ('<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" '
               'xmlns:qual="http://www.sbml.org/sbml/level3/version1/qual/version1" level="3" version="1"><model id="m">'
               f'<qual:listOfQualitativeSpecies>{sp}</qual:listOfQualitativeSpecies><qual:listOfTransitions>'
               f'{tr("X", x_terms)}{tr("Y", [(1, cmp_("geq", "X", 2))])}</qual:listOfTransitions></model></sbml>')
        path = os.path.join(self.dir, "multi.xml")
        with open(path, "w") as f:
            f.write(doc)
        net = from_sbml(path)          # variables: A>=1, B>=1, X>=1, X>=2, Y>=1
        self.assertEqual(net.n, 5)
        self.assertEqual(net.dnf[2], [[(0, True)]])                  # X>=1 when A
        self.assertEqual(net.dnf[3], [[(0, True), (1, True)]])       # X>=2 when A and B
        self.assertEqual(net.dnf[4], [[(3, True)]])                  # Y when X>=2

    def test_ginml_parameters(self):
        # A (input, 0..2) regulates X through two arcs (A=1 and A=2); B inhibits X; Y needs X>=2.
        # X: A at 1 and B absent -> 1; A at 2 and B absent -> 2; anything else -> 0 (no parameter).
        doc = """<?xml version="1.0"?><gxl><graph id="g" class="regulatory">
          <node id="A" maxvalue="2" input="true"/><node id="B" maxvalue="1"/>
          <node id="X" maxvalue="2"><parameter idActiveInteractions=" A:X:1" val="1"/>
            <parameter idActiveInteractions=" A:X:2" val="2"/></node>
          <node id="Y" maxvalue="1"><parameter idActiveInteractions="X:Y" val="1"/></node>
          <edge id="A:X" from="A" to="X" effects="1:positive 2:positive"/>
          <edge id="B:X" from="B" to="X" minvalue="1" sign="negative"/>
          <edge id="X:Y" from="X" to="Y" minvalue="2" sign="positive"/></graph></gxl>"""
        path = os.path.join(self.dir, "toy.ginml")
        with open(path, "w") as f:
            f.write(doc)
        net = from_ginml(path)          # variables: A>=1, A>=2, B>=1, X>=1, X>=2, Y>=1
        self.assertEqual(net.n, 6)
        self.assertIsNone(net.dnf[0])                                  # input
        self.assertIsNone(net.dnf[2])                                  # no incoming edge
        self.assertEqual(net.dnf[3], [[(0, True), (2, False)]])         # X>=1: A>=1 and not B
        self.assertEqual(net.dnf[4], [[(1, True), (2, False)]])         # X>=2: A>=2 and not B
        self.assertEqual(net.dnf[5], [[(4, True)]])                     # Y: X>=2
        nets, _ = load_folder(self.dir)
        self.assertIn("toy.ginml", [x.source for x in nets])

    def test_bnet_file(self):
        path = os.path.join(self.dir, "toy.bnet")
        with open(path, "w") as f:
            f.write("# comment\ntargets, factors\nX, A & !B | C\nY, !(X | A)\nZ, 1\nA, A\n")
        net = from_bnet(path)           # nodes: X, Y, Z, A, then atoms B, C
        self.assertEqual(net.n, 6)
        self.assertEqual(sorted(net.dnf[0]), [[(3, True), (4, False)], [(5, True)]])   # X = A & !B | C
        self.assertEqual(net.dnf[1], [[(0, False), (3, False)]])                      # Y = !X & !A
        self.assertIsNone(net.dnf[2])                                                 # constant
        self.assertIsNone(net.dnf[3])                                                 # A = A: input


if __name__ == "__main__":
    unittest.main()
