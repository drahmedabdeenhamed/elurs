"""Nested rules (proposal P4) against the simple guess and the lookup table, on the non-human models.

    python3 examples/benchmark_nested.py --out results/nested_nonhuman

Only genes with 5 to 10 regulators are scored. Models, genes, observations, noise, seeds and score are
those of examples/benchmark_table.py, whose code is reused: 200 simulated observations, 5% of labels
flipped, true regulators and signs given, 5 simulation seeds. Score: share of genes whose full truth
table is reproduced.

Written down before the first run (TRAINING_DATA.md, section 25):
- Pass only if the nested rule beats both the guess and the table, with both 95% intervals of the
  difference above zero (whole models resampled), and also scores higher than both without E. coli.
- If it fails, nothing changes. If it passes, it still needs one unseen model to confirm it.
- The guess and table scores must equal the saved ones in results/table_nonhuman for every gene and seed.
  If they do not, the observations differ and no verdict is given.
- The script stops if the output folder exists, so a run is never overwritten.
"""
import argparse, json, os, platform, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]

import numpy as np

import benchmark_table as bt
from genrule import bnet, logicbench as lb, nestedlearn, tablelearn
from genrule.data import Dataset, Example

METHODS = ["guess", "table", "nested"]
LOW, HIGH = 5, 10
ECOLI = "ecoli_iMC1010.bnet"
SAVED = "results/table_nonhuman/records.jsonl"


def nested_dnf(states, y, cand, sg):
    """The nested method on regulators renamed x0, x1, ...; rules come back over node numbers."""
    atoms = tuple(f"x{i}" for i in range(len(cand)))
    ex = [Example(frozenset(atoms[i] for i in np.flatnonzero(r)), bool(l)) for r, l in zip(states[:, cand], y)]
    res = nestedlearn.learn_nested(Dataset(atoms, "y", ex), {atoms[i]: sg[a] for i, a in enumerate(cand)})
    return [[(cand[int(l.atom[1:])], l.positive) for l in r.rule.body] for r in res.rules], res


def genes(net):
    return [v for v in bt.genes(net) if LOW <= len(lb.signs(net.dnf[v])) <= HIGH]


def job(args):
    net, seed = args
    states = lb.simulate(net, seed, bt.N_OBS)
    cols = {a: states[:, a] for a in range(net.n)}
    out = []
    for v in genes(net):
        truth, sg = net.dnf[v], lb.signs(net.dnf[v])
        cand = sorted(sg)
        y = lb.evaluate_dnf(truth, cols, bt.N_OBS) ^ (np.random.default_rng([seed, v]).random(bt.N_OBS) < bt.NOISE)
        found = {"guess": lb.convention(sg)}
        found["table"], _ = bt.table_dnf(states, y, cand, sg)
        found["nested"], res = nested_dnf(states, y, cand, sg)
        for m in METHODS:
            out.append(dict(model=net.source, node=v, regulators=len(cand), unknown_signs=sum(s is None for s in sg.values()),
                            seed=seed, method=m, unseen=res.unseen / res.combinations, **lb.compare(found[m], truth)))
    return out


def same_as_saved(recs, path):
    """True or False: the guess and the table score as in the saved run. None: no saved run."""
    if not os.path.exists(path):
        return None
    def key(r):
        return r["model"], r["node"], r["seed"], r["method"]
    with open(path) as f:
        old = {key(r): r["exact"] for r in map(json.loads, f)
               if r["method"] in ("guess", "table") and LOW <= r["regulators"] <= HIGH}
    return old == {key(r): r["exact"] for r in recs if r["method"] != "nested"}


def summarize(recs, same):
    score = defaultdict(lambda: defaultdict(list))
    for r in recs:
        score[r["method"]][r["model"], r["node"]].append(r["exact"])
    mean = {m: {g: float(np.mean(x)) for g, x in d.items()} for m, d in score.items()}
    lines = [f"Exact = share of genes whose truth table is reproduced (mean of {len({r['seed'] for r in recs})} seeds); "
             f"{LOW} to {HIGH} regulators, {bt.N_OBS} observations, noise {bt.NOISE}. Intervals resample whole models.", "",
             "| Genes | Number | Guess | Table | Nested | Nested minus guess (95%) | Nested minus table (95%) |", "|---" * 7 + "|"]
    avg, low = {}, {}
    for lab, keep in (("All", lambda g: True), ("Without E. coli", lambda g: g[0] != ECOLI)):
        gs = sorted(g for g in mean["nested"] if keep(g))
        if not gs:
            continue
        avg[lab] = {m: float(np.mean([mean[m][g] for g in gs])) for m in METHODS}
        cells = []
        for other in ("guess", "table"):
            by = defaultdict(list)
            for g in gs:
                by[g[0]].append(mean["nested"][g] - mean[other][g])
            s, n = np.array([sum(x) for x in by.values()]), np.array([len(x) for x in by.values()])
            i = np.random.default_rng(0).integers(0, len(s), (10_000, len(s)))
            a, b = np.percentile(s[i].sum(1) / n[i].sum(1), [2.5, 97.5])
            low[lab, other] = a
            cells.append(f"{avg[lab]['nested'] - avg[lab][other]:+.3f} ({a:+.3f} to {b:+.3f})")
        lines.append(f"| {lab} | {len(gs)} | " + " | ".join(f"{avg[lab][m]:.3f}" for m in METHODS) + " | " + " | ".join(cells) + " |")
    both = {g for g in mean["nested"] if any(r["unknown_signs"] for r in recs if (r["model"], r["node"]) == g)}
    lines += ["", f"Genes with a regulator that acts both ways (no nested rule can be exact there): {len(both)}.",
              "Guess and table scores equal to the saved run: " + {True: "yes", False: "NO", None: "no saved run found"}[same] + "."]
    if same is not True or len(avg) < 2:
        verdict = "NO VERDICT (the observations could not be matched to the saved run, or a gene group is empty)"
    else:
        ok = all(low["All", o] > 0 and avg[lab]["nested"] > avg[lab][o] for o in ("guess", "table") for lab in avg)
        verdict = "PASS (one unseen model must still confirm it)" if ok else "FAIL (nothing changes)"
    return "\n".join(lines + ["", f"Pass mark set before the run: {verdict}."])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} already exists. Nothing was run and nothing was changed.")
    t0 = time.time()
    nets = [n for f in bt.FOLDERS for n in bnet.load_folder(f, bt.RESERVED)[0]]
    if not nets:
        sys.exit("No models found. Run this from the ELURS folder.")
    print(f"{len(nets)} models, {sum(len(genes(n)) for n in nets)} genes with {LOW} to {HIGH} regulators", flush=True)
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(job, (n, s)) for n in nets for s in bt.SEEDS]
        for i, f in enumerate(as_completed(jobs), 1):
            recs += f.result()
            print(f"\r{i} of {len(jobs)} parts done", end="", flush=True)
    recs.sort(key=lambda r: (r["model"], r["node"], r["seed"], r["method"]))
    text = summarize(recs, same_as_saved(recs, SAVED))
    os.makedirs(a.out)                                   # fails if the folder appeared meanwhile
    with open(os.path.join(a.out, "records.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(text + "\n")
    code = (__file__, bt.__file__, nestedlearn.__file__, tablelearn.__file__, lb.__file__, bnet.__file__)
    man = dict(date=time.strftime("%Y-%m-%d %H:%M %Z"), models=sorted(n.source for n in nets), n_obs=bt.N_OBS, noise=bt.NOISE,
               seeds=bt.SEEDS, python=platform.python_version(), numpy=np.__version__, seconds=round(time.time() - t0),
               code_sha={os.path.basename(p): lb.sha(p) for p in code})
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"\n\n{text}\n\nSaved in {a.out} ({man['seconds']} s)")


if __name__ == "__main__":
    main()
