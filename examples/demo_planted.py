# SPDX-License-Identifier: MIT
"""Phase 0 demo: recover a planted rule set with each baseline generator."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from genrule import Engine, RandomGenerator, SoftmaxGenerator, Verifier, evaluate, forward_chain, planted

data, hidden = planted(n_atoms=12, n_rules=3, max_body=2, n_examples=600, noise=0.05, seed=7)
train, test = data.split(0.7)
print("Hidden rules:")
for r in hidden:
    print("   ", r)
print(f"Train: {len(train.examples)} examples ({train.positives} positive)\n")

gens = {
    "random": RandomGenerator(max_body=2, allow_negation=False, seed=1),
    "greedy (T=0)": SoftmaxGenerator(max_body=2, temperature=0.0, allow_negation=False),
    "sampled (T=2)": SoftmaxGenerator(max_body=2, temperature=2.0, allow_negation=False, seed=1),
}
for name, gen in gens.items():
    print(f"== {name}")
    res = Engine(gen, Verifier(min_support=5, min_confidence=0.75)).run(train, verbose=(name == "greedy (T=0)"))
    m = evaluate(res.rules, hidden, test)
    print(f"   {len(res.history)} steps, soundness {res.soundness_rate:.2f}")
    for r in res.rules:
        print("   ", r)
    print("   ", {k: round(v, 3) for k, v in m.items()})

# Deduction: explain one prediction with its derivation trace
greedy = Engine(SoftmaxGenerator(max_body=2, allow_negation=False), Verifier(min_support=5, min_confidence=0.75)).run(train).rules
ex = next(e for e in test.examples if e.label and "y" in forward_chain(e.facts, greedy).facts)
closure = forward_chain(ex.facts, greedy)
print("\nWhy is y true for", sorted(ex.facts), "?")
for s in closure.explain("y"):
    print("   ", s)
