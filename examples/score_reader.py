# SPDX-License-Identifier: MIT
"""Score the web page's literature reader on the SIGNOR validation set. Totals only, never sentences.

    python3 examples/score_reader.py results/reader_validation/reader_round0.py results/reader_validation/reader_round1.py

Each argument is a saved copy of genrule/bulk.py, one per round. From round 2 on, its gene names are saved
beside it (reader_round2_names.py and .json) and used in place of the current ones. Definitions (TRAINING_DATA.md, section 22,
written before the first scoring):
  correct          same regulator, target and sign as an arrow SIGNOR curated from that sentence
  wrong sign       the pair and direction match, the sign does not
  wrong direction  the pair is read only the other way round
  missed           the pair is not read
  recall           correct / expected arrows
  precision        read arrows that match / all signed arrows read. A lower bound: SIGNOR may not
                   list every link a sentence states
A rule that needs several genes ('A & B -> C', from "A and B together activate C") counts as one link per
gene, A -> C and B -> C, since SIGNOR lists links between two genes (added on 2026-12-29; no earlier round has such rules).
A family the reader names (AKT, ERK, NF-kB) matches any of its member genes. Intervals: 95%,
resampling sentences (one per paper) 2,000 times. The test set is refused here on purpose.
"""
import csv, hashlib, importlib.util, json, os, random, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from genrule.lexicon import FAMILIES
from genrule.literature import atom

SET = os.path.join(ROOT, "training", "signor", "signor_validation.csv")
OUT = os.path.join(ROOT, "results", "reader_validation")
MEMBERS = {atom(f): {atom(m) for m in mem} for f, (_, mem) in FAMILIES.items()}
KEYS = ("expected", "correct", "wrong sign", "wrong direction", "missed", "read", "read_ok", "both_named")


def arrow(text):
    a, b = text.split(" -> ")
    return atom(a.lstrip("~").strip()), atom(b.strip()), not a.strip().startswith("~")


def links(rule):
    """The links in one rule: 'A & ~B -> C' gives A -> C and ~B -> C; a rule with one gene gives its own arrow."""
    body, head = rule.split(" -> ")
    return {arrow(f"{a} -> {head}") for a in body.split(" & ")}


def same(read, gene):
    return read == gene or gene in MEMBERS.get(read, ())


def score_item(expected, read):
    c = dict.fromkeys(KEYS, 0)
    c["expected"], c["read"] = len(expected), len(read)
    for a, b, sign in expected:
        fwd = {s for x, y, s in read if same(x, a) and same(y, b)}
        rev = any(same(x, b) and same(y, a) for x, y, _ in read)
        c["correct" if sign in fwd else "wrong sign" if fwd else "wrong direction" if rev else "missed"] += 1
    c["read_ok"] = sum(any(same(x, a) and same(y, b) and s == t for a, b, t in expected) for x, y, s in read)
    return c


def load(path):
    names = path[:-3] + "_names.py"
    if os.path.exists(names):                             # 'from .names import ...' in the copy finds this one
        spec = importlib.util.spec_from_file_location("genrule.names", names)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.PATH = path[:-3] + "_names.json"
        sys.modules["genrule.names"] = mod
    spec = importlib.util.spec_from_file_location("genrule.saved_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def totals(rows):
    t = {k: sum(r[k] for r in rows) for k in KEYS}
    t["recall"] = t["correct"] / t["expected"] if t["expected"] else 0.0
    t["precision"] = t["read_ok"] / t["read"] if t["read"] else 0.0
    return t


def interval(f, n, seed=0, times=2000):
    rng = random.Random(seed)
    v = sorted(f([rng.randrange(n) for _ in range(n)]) for _ in range(times))
    return round(v[int(.025 * times)], 3), round(v[int(.975 * times)], 3)


def main(paths):
    from genrule.lexicon import nodes_for
    with open(SET, newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    runs = {}
    for p in paths:
        mod, rows = load(p), []
        for it in items:
            exp = [arrow(x) for x in it["expected"].split(" ; ")]
            got = mod.read_one(it["sentence"], "literature")
            c = score_item(exp, {x for r in got["rules"] for x in links(r["rule"])})
            named = {atom(n.id) for n in nodes_for(mod._spell(it["sentence"]))}
            c["both_named"] = sum(any(same(n, a) for n in named) and any(same(n, b) for n in named) for a, b, _ in exp)
            c["error"] = got["status"] == "error"
            rows.append(c)
        runs[p] = rows
        t, n = totals(rows), len(rows)
        print(f"\n{os.path.basename(p)} (SHA-256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}), {n} sentences")
        print("  " + ", ".join(f"{k} {t[k]}" for k in KEYS) + f", crashes {sum(r['error'] for r in rows)}")
        for k in ("recall", "precision"):
            print(f"  {k} {t[k]:.3f}, 95% interval {interval(lambda ix: totals([rows[i] for i in ix])[k], n)}")
    if len(paths) == 2:
        a, b = (runs[p] for p in paths)
        for k in ("recall", "precision"):
            d = totals(b)[k] - totals(a)[k]
            iv = interval(lambda ix: totals([b[i] for i in ix])[k] - totals([a[i] for i in ix])[k], len(a))
            print(f"\n{k}: second minus first {d:+.3f}, 95% interval {iv}")
    out, sha = os.path.join(OUT, "scores.json"), hashlib.sha256(open(SET, "rb").read()).hexdigest()
    old = {}
    if os.path.exists(out):                               # keep the rounds not scored this time
        with open(out) as f:
            old = json.load(f)
    kept = old.get("totals", {}) if old.get("set_sha256") == sha else {}
    with open(out, "w") as f:
        json.dump({"set_sha256": sha, "totals": {**kept, **{os.path.basename(p): totals(r) for p, r in runs.items()}}}, f, indent=1)


if __name__ == "__main__":
    if len(sys.argv) < 2 or any("signor" in a for a in sys.argv[1:]):
        sys.exit(__doc__)
    main(sys.argv[1:])
