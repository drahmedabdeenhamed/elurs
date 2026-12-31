# SPDX-License-Identifier: MIT
import json, os, random, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.kgml import merge, read_kgml, shape
from genrule.pathways import grow, make_pathway_task

TOY = """<?xml version="1.0"?><pathway name="path:toy" title="toy">
<entry id="1" name="hsa:1" type="gene"/><entry id="2" name="hsa:2" type="gene"/>
<entry id="3" name="hsa:3" type="gene"/><entry id="4" name="hsa:4" type="gene"/>
<entry id="5" name="hsa:1" type="gene"/><entry id="6" name="ko:K1" type="ortholog"/>
<entry id="7" name="path:x" type="map"/>
<entry id="9" name="undefined" type="group"><component id="3"/><component id="6"/></entry>
<relation entry1="1" entry2="2" type="PPrel"><subtype name="activation" value="--&gt;"/></relation>
<relation entry1="2" entry2="3" type="PPrel"><subtype name="phosphorylation" value="+p"/></relation>
<relation entry1="9" entry2="4" type="GErel"><subtype name="expression" value="--&gt;"/></relation>
<relation entry1="4" entry2="5" type="PPrel"><subtype name="inhibition" value="--|"/></relation>
<relation entry1="4" entry2="7" type="PPrel"><subtype name="activation" value="--&gt;"/></relation>
<relation entry1="1" entry2="4" type="PPrel"><subtype name="binding/association" value="---"/></relation>
</pathway>"""


class TestKGML(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".xml")
        with os.fdopen(fd, "w") as f:
            f.write(TOY)

    def tearDown(self):
        os.remove(self.path)

    def test_shape_has_no_names(self):
        n, edges, binding, cx = read_kgml(self.path)
        # entries 1 and 5 are the same gene; 3 and the ortholog form one complex; the map link is dropped
        self.assertEqual(n, 4)
        self.assertEqual(binding, 1)
        self.assertEqual(cx, [2])
        self.assertEqual(sorted(s for _, _, s in edges), [-1, 1, 1, 1])
        s = shape(n, edges, binding, cx)
        self.assertEqual(s["feedback_loops"], 1)            # 1 -> 2 -> complex -> 4 -| 1, across an expression edge
        self.assertEqual(s["nodes_in_loops"], 4)
        self.assertNotIn("hsa", json.dumps(s))
        self.assertEqual(merge([s, s])["edges"], 8)


class TestPathwayTasks(unittest.TestCase):
    SHAPE = {"nodes": 40, "sources": 5, "inhibition_share": 0.3, "nodes_in_loops": 4,
             "complex_sizes": {"2": 3}, "fan_in": {"1": 20, "2": 8, "3": 2}}

    def test_rules_follow_conventions(self):
        net = grow(self.SHAPE, random.Random(1), n=25)
        for v in range(net.n):
            inh = {r for r, s in net.regs[v] if s < 0}
            for body in net.rules[v]:
                self.assertTrue(inh <= {a for a, pos in body if not pos})   # every inhibitor vetoes every rule

    def test_task(self):
        t = make_pathway_task(self.SHAPE, random.Random(2))
        self.assertTrue(t.hidden)
        self.assertTrue(all(r.head == "y" and r.size <= 3 for r in t.hidden))
        self.assertTrue(all(a.startswith("x") for a in t.train.atoms))
        if any(not l.positive for r in t.hidden for l in r.body):
            self.assertTrue(t.negation)


if __name__ == "__main__":
    unittest.main()
