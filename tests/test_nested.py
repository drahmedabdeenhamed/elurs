# SPDX-License-Identifier: MIT
"""Nested-rule learner (genrule.nestedlearn), on made-up rules only. No published model is read."""
import itertools, os, random, sys, tempfile, unittest
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "examples")]
from genrule.data import Dataset, Example
from genrule.nestedlearn import learn_nested


def rows(atoms):
    for bits in itertools.product((False, True), repeat=len(atoms)):
        yield frozenset(a for a, b in zip(atoms, bits) if b)


def run_steps(steps, facts):
    """steps: (regulator, deciding state, outcome) in order."""
    for a, state, outcome in steps:
        if (a in facts) == state:
            return outcome
    return not steps[-1][2]


def random_nested(rng, k):
    atoms = tuple(f"x{i}" for i in range(k))
    signs = {a: rng.random() < 0.6 for a in atoms}
    steps = []
    for a in rng.sample(atoms, k):
        outcome = rng.random() < 0.5
        steps.append((a, signs[a] == outcome, outcome))
    return atoms, signs, steps


def answer(result, facts):
    return any(r.rule.fires(facts) for r in result.rules)


class TestNested(unittest.TestCase):
    def test_recovers_a_known_rule_from_clean_data(self):
        rng = random.Random(1)
        for k in (1, 2, 5, 6, 7):
            for _ in range(4):
                atoms, signs, steps = random_nested(rng, k)
                data = Dataset(atoms, "y", [Example(f, run_steps(steps, f)) for f in rows(atoms)])
                for given in (signs, None):              # with the signs, then with every sign unknown
                    res = learn_nested(data, given)
                    self.assertEqual(res.errors, 0)
                    for f in rows(atoms):
                        self.assertEqual(answer(res, f), run_steps(steps, f))

    def test_rules_say_what_the_steps_say(self):
        rng = random.Random(2)
        for _ in range(20):
            atoms, signs, _ = random_nested(rng, 5)
            data = Dataset(atoms, "y", [Example(frozenset(a for a in atoms if rng.random() < 0.5), rng.random() < 0.5)
                                        for _ in range(40)])
            res = learn_nested(data, signs)
            steps = [(s.atom, s.state, s.outcome) for s in res.steps]
            self.assertEqual(res.default, not res.steps[-1].outcome)
            for f in rows(atoms):
                self.assertEqual(answer(res, f), run_steps(steps, f))
            self.assertEqual(res.errors, sum(answer(res, e.facts) != e.label for e in data.examples))

    def test_signs_are_respected_and_every_regulator_is_used(self):
        rng = random.Random(3)
        for _ in range(20):                              # labels are pure noise
            atoms, signs, _ = random_nested(rng, 6)
            data = Dataset(atoms, "y", [Example(frozenset(a for a in atoms if rng.random() < 0.5), rng.random() < 0.5)
                                        for _ in range(60)])
            used = {(l.atom, l.positive) for r in learn_nested(data, signs).rules for l in r.rule.body}
            self.assertEqual(used, set(signs.items()))

    def test_no_nested_rule_does_better(self):
        """Against a plain list of every order and every outcome, on noisy labels: errors, then switches."""
        rng = random.Random(4)
        for unknown in (False, True):
            for _ in range(5):
                atoms, signs, steps = random_nested(rng, 4)
                if unknown:
                    signs[atoms[0]] = None
                ex = []
                for _ in range(25):
                    f = frozenset(a for a in atoms if rng.random() < 0.5)
                    ex.append(Example(f, run_steps(steps, f) ^ (rng.random() < 0.2)))
                low = None
                for order in itertools.permutations(atoms):
                    for outs in itertools.product((False, True), repeat=4):
                        states = [[signs[a] == o] if signs[a] is not None else [False, True] for a, o in zip(order, outs)]
                        for st in itertools.product(*states):
                            s = list(zip(order, st, outs))
                            c = (sum(run_steps(s, e.facts) != e.label for e in ex), sum(p != q for p, q in zip(outs, outs[1:])))
                            low = c if low is None else min(low, c)
                res = learn_nested(Dataset(atoms, "y", ex), signs)
                self.assertEqual((res.errors, res.switches), low)

    def test_ties(self):
        """No observations: the fewest switches (0), then closest to the simple guess, here a AND b AND NOT c."""
        res = learn_nested(Dataset(("a", "b", "c"), "y", []), {"a": True, "b": True, "c": False})
        self.assertEqual([str(r.rule) for r in res.rules], ["a & b & ~c -> y"])
        self.assertEqual((res.errors, res.switches, res.unseen), (0, 0, 8))
        self.assertTrue(res.rules[0].uncertain)
        res = learn_nested(Dataset(("a", "b"), "y", []))  # unknown signs count as activators in the guess
        self.assertEqual(sorted(str(r.rule) for r in res.rules), ["a -> y", "b -> y"])

    def test_number_of_regulators(self):
        for k in (0, 11):
            with self.assertRaises(ValueError):
                learn_nested(Dataset(tuple(f"x{i}" for i in range(k)), "y", []))


class TestBenchmarkScript(unittest.TestCase):
    def test_made_up_model_from_start_to_summary(self):
        import benchmark_nested as bn
        from genrule import bnet
        with tempfile.TemporaryDirectory() as d:
            for name in (bn.ECOLI, "made_up.bnet"):
                with open(os.path.join(d, name), "w") as f:
                    f.write("targets, factors\n" + "".join(f"g{i}, g{i}\n" for i in range(5)) + "g5, !g4 & (g0 | g1 | g2 & g3)\n"
                            "g6, g0 & g1\n")
            nets = bnet.load_folder(d)[0]
            self.assertEqual([len(bn.genes(n)) for n in nets], [1, 1])      # g5 only: g6 has 2 regulators
            recs = [r for n in nets for s in (0, 1) for r in bn.job((n, s))]
            self.assertEqual(len(recs), 2 * 2 * 3)
            self.assertIsNone(bn.same_as_saved(recs, os.path.join(d, "none.jsonl")))
            text = bn.summarize(recs, True)
            self.assertIn("| All | 2 |", text)
            self.assertIn("| Without E. coli | 1 |", text)
            self.assertRegex(text, "PASS|FAIL")
            self.assertIn("NO VERDICT", bn.summarize(recs, False))


if __name__ == "__main__":
    unittest.main()
