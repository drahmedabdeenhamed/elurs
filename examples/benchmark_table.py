"""Lookup-table method against the trained learner and the simple guess, on the non-human models.

    python3 examples/benchmark_table.py --out results/table_nonhuman

For every gene with 2 to 10 regulators: 200 simulated observations, 5% of labels flipped, true
regulators and signs given, 5 simulation seeds. These are the settings of the main comparison in
genrule/logicbench.py, whose functions are used unchanged. Score: share of genes whose full truth
table is reproduced.

Written down before the first run:
- Keep the table method only if it beats both others on genes with 3 or 4 regulators and is no worse
  than the learner on genes with 2.
- The learner was trained on these models, so the comparison favors it.
- Reserved models are not read: `load_folder` skips the EXCLUDE.txt lists, and names containing
  "breast", "zanudo", "fumia" or "montagud" are dropped here.
- Models with multi-level genes are scored over all combinations of their on/off switches, including
  some that cannot occur (level 2 without level 1). This lowers every method's score there.
"""
import argparse, json, os, random, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from genrule import bnet, logicbench as lb, tablelearn
from genrule.data import Dataset, Example
from genrule.learned import DEFAULT_WEIGHTS, RuleGenModel

FOLDERS = ["training/bnms", "training/bnms/cana", "training/bnms/new-models"]
RESERVED = ["breast", "zanudo", "fumia", "montagud"]
N_OBS, NOISE, SEEDS = 200, 0.05, [0, 1, 2, 3, 4]
METHODS = ["guess", "learner", "table"]
GROUPS = [("2", 2, 2), ("3-4", 3, 4), ("5-10", 5, 10)]


def table_dnf(states, y, cand, sg):
    """The table method on regulators renamed x0, x1, ...; rules come back over node numbers."""
    atoms = tuple(f"x{i}" for i in range(len(cand)))
    ex = [Example(frozenset(atoms[i] for i in np.flatnonzero(r)), bool(l)) for r, l in zip(states[:, cand], y)]
    res = tablelearn.learn_table(Dataset(atoms, "y", ex), {atoms[i]: sg[a] for i, a in enumerate(cand)})
    return [[(cand[int(l.atom[1:])], l.positive) for l in r.rule.body] for r in res.rules], res


def genes(net):
    return [v for v in range(net.n) if net.dnf[v] and 2 <= len(lb.signs(net.dnf[v])) <= tablelearn.MAX_REGULATORS]


def job(args):
    net, weights, seed = args
    model = RuleGenModel.load(weights)
    states = lb.simulate(net, seed, N_OBS)
    cols = {a: states[:, a] for a in range(net.n)}
    out = []
    for v in genes(net):
        truth, sg = net.dnf[v], lb.signs(net.dnf[v])
        cand = sorted(sg)
        y = lb.evaluate_dnf(truth, cols, N_OBS) ^ (np.random.default_rng([seed, v]).random(N_OBS) < NOISE)
        rng = random.Random(f"{seed}/{v}/arrows_signed/{N_OBS}/{NOISE}")
        found = {"guess": lb.convention(sg), "learner": lb.generate("learned", states, y, cand, sg, rng, model)}
        found["table"], res = table_dnf(states, y, cand, sg)
        for m in METHODS:
            out.append(dict(model=net.source, node=v, regulators=len(cand), seed=seed, method=m,
                            unseen=res.unseen / res.combinations, **lb.compare(found[m], truth)))
    return out


def summarize(recs):
    score, size = defaultdict(lambda: defaultdict(list)), {}
    for r in recs:
        g = (r["model"], r["node"])
        size[g] = r["regulators"]
        score[r["method"]][g].append(r["exact"])
    mean = {m: {g: float(np.mean(x)) for g, x in d.items()} for m, d in score.items()}
    lines = [f"Exact = share of genes whose truth table is reproduced (mean of {len({r['seed'] for r in recs})} seeds); "
             f"{N_OBS} observations, noise {NOISE}. Intervals resample whole models.", "",
             "| Regulators | Genes | Guess | Learner | Table | Table minus learner (95%) | Table minus guess (95%) |", "|---" * 7 + "|"]
    avg = {}
    for lab, lo, hi in GROUPS:
        gs = sorted(g for g, k in size.items() if lo <= k <= hi)
        if not gs:
            continue
        avg[lab] = {m: float(np.mean([mean[m][g] for g in gs])) for m in METHODS}
        cells = []
        for other in ("learner", "guess"):
            by = defaultdict(list)
            for g in gs:
                by[g[0]].append(mean["table"][g] - mean[other][g])
            s, n = np.array([sum(x) for x in by.values()]), np.array([len(x) for x in by.values()])
            i = np.random.default_rng(0).integers(0, len(s), (10_000, len(s)))
            a, b = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])
            cells.append(f"{avg[lab]['table'] - avg[lab][other]:+.3f} ({a:+.3f} to {b:+.3f})")
        lines.append(f"| {lab} | {len(gs)} | " + " | ".join(f"{avg[lab][m]:.3f}" for m in METHODS) + " | " + " | ".join(cells) + " |")
    if "2" in avg and "3-4" in avg:
        ok = avg["3-4"]["table"] > max(avg["3-4"]["learner"], avg["3-4"]["guess"]) and avg["2"]["table"] >= avg["2"]["learner"]
        lines += ["", f"Rule set before the run: {'KEEP the table method' if ok else 'DO NOT KEEP the table method'}."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folders", nargs="+", default=FOLDERS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    t0 = time.time()
    nets = [n for f in a.folders for n in bnet.load_folder(f, RESERVED)[0]]
    if not nets:
        sys.exit("No models found. Run this from the ELURS folder.")
    print(f"{len(nets)} models, {sum(len(genes(n)) for n in nets)} genes with 2 to 10 regulators", flush=True)
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(job, (n, DEFAULT_WEIGHTS, s)) for n in nets for s in SEEDS]
        for i, f in enumerate(as_completed(jobs), 1):
            recs += f.result()
            print(f"\r{i} of {len(jobs)} parts done", end="", flush=True)
    recs.sort(key=lambda r: (r["model"], r["node"], r["seed"], r["method"]))
    text = summarize(recs)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    man = dict(date=time.strftime("%Y-%m-%d %H:%M %Z"), models=sorted(n.source for n in nets), n_obs=N_OBS, noise=NOISE, seeds=SEEDS,
               weights_sha=lb.sha(DEFAULT_WEIGHTS), seconds=round(time.time() - t0),
               code_sha={os.path.basename(p): lb.sha(p) for p in (__file__, tablelearn.__file__, lb.__file__, bnet.__file__)})
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"\n\n{text}\n\nSaved in {a.out} ({man['seconds']} s)")


if __name__ == "__main__":
    main()
