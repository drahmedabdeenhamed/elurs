# SPDX-License-Identifier: MIT
import os, random, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
except ImportError:  # the learned generator is optional
    np = None

from genrule import Engine, Verifier, recovery
from genrule.benchmarks import hard_suite, make_task


@unittest.skipIf(np is None, "numpy not installed")
class TestLearned(unittest.TestCase):
    def test_features_and_valid_tokens(self):
        from genrule.learned import N_FEATURES, TaskArrays, action_features
        from genrule.rules import Literal
        t = make_task(random.Random(1), n_atoms=5, max_body=2, negation=True)
        T = TaskArrays(t.train, True)
        fn = T.y.copy()
        F, acts = action_features(T, fn, [], 2, 5, 0.75, 0.0, 0.5)
        self.assertEqual(F.shape, (11, N_FEATURES))        # 10 literals + STOP
        self.assertEqual(acts[-1], "STOP")
        F, acts = action_features(T, fn, [Literal("x0")], 2, 5, 0.75, 0.0, 0.5)
        self.assertNotIn(Literal("x0", False), acts)        # an atom is used once per body
        self.assertEqual(acts[-1], "END")
        F, acts = action_features(T, fn, [Literal("x0"), Literal("x1")], 2, 5, 0.75, 0.0, 0.5)
        self.assertEqual(acts, ["END"])                     # body is full

    def test_save_load_roundtrip(self):
        from genrule.learned import RuleGenModel
        m = RuleGenModel.init((8, 4), seed=3)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.json")
            m.save(p)
            m2 = RuleGenModel.load(p)
        self.assertTrue(all(np.allclose(a, b) for a, b in zip(m.params(), m2.params())))

    def test_gradient_matches_finite_difference(self):
        from genrule.learned import N_FEATURES, RuleGenModel
        rng = np.random.default_rng(0)
        for hidden in [(5,), (6, 4, 3)]:
            m = RuleGenModel.init(hidden, seed=1)
            F = rng.normal(size=(6, N_FEATURES)); w = np.array([0, 0, 1.0, 0, 0.5, 0])
            f = lambda: float(w @ np.log(m.probs(F)))
            grads = m.grad_logp(F, w)
            for P, G in zip(m.params(), grads):
                idx = tuple(rng.integers(0, n) for n in P.shape)
                eps = 1e-6
                P[idx] += eps; up = f(); P[idx] -= 2 * eps; dn = f(); P[idx] += eps
                self.assertAlmostEqual(G[idx], (up - dn) / (2 * eps), places=5)

    def test_loads_v1_single_layer_files(self):
        import json
        from genrule.learned import N_FEATURES, RuleGenModel
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v1.json")
            json.dump({"n_features": N_FEATURES, "W1": [[0.1] * N_FEATURES] * 3, "b1": [0] * 3, "w2": [1, 2, 3], "b2": 0}, open(p, "w"))
            self.assertEqual(RuleGenModel.load(p).layers, (3,))

    def test_shipped_model_recovers_planted_rules(self):
        from genrule.learned import LearnedGenerator
        t = hard_suite(range(1), ["planted-12x2"])[0]
        res = Engine(LearnedGenerator(max_body=t.max_body, allow_negation=False), Verifier(5, 0.75)).run(t.train)
        self.assertGreaterEqual(recovery(res.rules, t.hidden)["recall"], 2 / 3)

    def test_chat_learn_with_model(self):
        from genrule.chat import Session
        s = Session()
        csv = os.path.join(os.path.dirname(__file__), "..", "examples", "synthetic_biomarkers.csv")
        s.handle(f"learn rules for phase_acute from {csv} with model")
        self.assertIn("CRP_high & IL6_high -> phase_acute", [str(r) for r in s.rules])

    @unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(__file__), "..", "genrule", "train.py")),
                         "a release has no training code")
    def test_quick_training_runs(self):
        from genrule.train import main
        with tempfile.TemporaryDirectory() as d:
            main(["--tasks", "10", "--epochs", "1", "--rl-tasks", "2", "--layers", "8", "8", "--out", os.path.join(d, "m.json")])
            self.assertTrue(os.path.exists(os.path.join(d, "m.json")))


if __name__ == "__main__":
    unittest.main()
