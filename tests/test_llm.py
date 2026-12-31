# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from genrule import Engine, LLMGenerator, ScriptedBackend, Verifier, planted, recovery, rule_schema
from genrule.llm import ClaudeBackend, build_prompt
from genrule.engine import Engine as _E


def lit(atom, negated=False):
    return {"atom": atom, "negated": negated}


def rule(*lits):
    return {"action": "rule", "body": list(lits), "rationale": ""}


class TestSchema(unittest.TestCase):
    def test_atoms_are_an_enum(self):
        s = rule_schema(["b", "a"], allow_negation=False)
        item = s["properties"]["body"]["items"]
        self.assertEqual(item["properties"]["atom"]["enum"], ["a", "b"])
        self.assertNotIn("negated", item["properties"])


class TestLLMGenerator(unittest.TestCase):
    def setUp(self):
        self.data, self.hidden = planted(n_atoms=10, n_rules=3, max_body=2, n_examples=500, noise=0.0, seed=3)

    def test_recovers_planted_rules_from_good_answers(self):
        answers = [rule(*(lit(l.atom) for l in sorted(r.body))) for r in self.hidden]
        gen = LLMGenerator(ScriptedBackend(answers), max_body=2, allow_negation=False)
        res = Engine(gen, Verifier(min_support=5, min_confidence=0.9)).run(self.data)
        self.assertEqual(recovery(res.rules, self.hidden), {"precision": 1.0, "recall": 1.0})
        self.assertEqual(gen.invalid_rate, 0.0)

    def test_invalid_answers_are_retried_with_feedback(self):
        good = rule(*(lit(l.atom) for l in sorted(self.hidden[0].body)))
        bad = [rule(lit("nope")), rule(lit("x1"), lit("x1")), rule(lit("x1"), lit("x2"), lit("x3")),
               rule(lit("x1", negated=True))]
        backend = ScriptedBackend(bad + [good])
        gen = LLMGenerator(backend, max_body=2, allow_negation=False, max_retries=4)
        ctx = _E(gen)._context(self.data, [], {}, 0)
        self.assertEqual(gen.propose(ctx), self.hidden[0])
        self.assertIn("'nope' is not an input atom", backend.prompts[1])
        self.assertIn("appears twice", backend.prompts[2])
        self.assertIn("at most 2", backend.prompts[3])
        self.assertIn("negated conditions are not allowed", backend.prompts[4])
        self.assertAlmostEqual(gen.invalid_rate, 4 / 5)

    def test_gives_up_after_retries(self):
        gen = LLMGenerator(ScriptedBackend([rule(lit("nope"))] * 5), max_retries=2)
        ctx = _E(gen)._context(self.data, [], {}, 0)
        self.assertEqual(repr(gen.propose(ctx)), "<STOP>")
        self.assertEqual(len(gen.log), 3)

    def test_rejections_reach_the_prompt(self):
        weak = rule(lit("x0"))
        backend = ScriptedBackend([weak])
        gen = LLMGenerator(backend, max_body=2, allow_negation=False)
        Engine(gen, Verifier(min_support=5, min_confidence=0.9)).run(self.data)
        self.assertIn("x0 -> y   [low confidence]", backend.prompts[1])

    def test_descriptions_in_prompt(self):
        gen = LLMGenerator(ScriptedBackend([]), descriptions={"x1": "fever above 38C"})
        ctx = _E(gen)._context(self.data, [], {}, 0)
        self.assertIn("fever above 38C", build_prompt(ctx, 2, True, gen.descriptions))


class FakeResponse:
    class _U: input_tokens, output_tokens = 100, 20
    class _B:
        type = "text"
        text = '{"action": "stop", "body": [], "rationale": "done"}'
    def __init__(self, stop="end_turn"):
        self.stop_reason, self.usage, self.content = stop, self._U(), [self._B()]


class FakeClient:
    def __init__(self, stop="end_turn"):
        self.kwargs, self.stop = None, stop
        outer = self
        class M:
            def create(self, **kw):
                outer.kwargs = kw
                return FakeResponse(outer.stop)
        self.messages = M()
        self.beta = type("B", (), {"messages": M()})()


class TestClaudeBackend(unittest.TestCase):
    def test_request_shape(self):
        c = FakeClient()
        b = ClaudeBackend(client=c)
        out = b.complete("sys", "prompt", rule_schema(["a"]))
        self.assertEqual(out["action"], "stop")
        self.assertEqual(c.kwargs["model"], "claude-opus-5-5")
        self.assertEqual(c.kwargs["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(c.kwargs["fallbacks"], "default")
        self.assertEqual((b.calls, b.input_tokens, b.output_tokens), (1, 100, 20))

    def test_refusal_raises(self):
        from genrule import LLMError
        with self.assertRaises(LLMError):
            ClaudeBackend(client=FakeClient("refusal")).complete("s", "p", {})


if __name__ == "__main__":
    unittest.main()
