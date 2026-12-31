# SPDX-License-Identifier: MIT
"""Arrow benchmark: signed arrows read from sentences, graded by human labels and by INDRA.

    python3 -m genrule.arrowbench translate training/labels/labels_fandy_2.csv --with pattern ollama:gemma2:9b --out results/arrows
    python3 -m genrule.arrowbench indra training/labels/labels_fandy_2.csv --out results/arrows
    python3 -m genrule.arrowbench score training/labels/labels_fandy_2.csv --out results/arrows

Each translator sees the passage and the two node names, never the model's claimed effect or the
label. Answers are saved per translator, so a stopped run resumes. Rows labelled Unclear are left out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from .indra import Indra, grade, names_for, verdict
from .signor import Signor
from .translate import SCHEMA, SYSTEM, make


def rows_of(path):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["q1"] in ("Yes", "No")]


def gold_amount(r):
    v = (r["q2"] or "").strip().lower()
    return {"activates": "increases", "inhibits": "decreases"}.get(v, v)


def file_of(out, name):
    return os.path.join(out, "answers_" + re.sub(r"[^A-Za-z0-9.]+", "_", name) + ".json")


def translate(rows, name, out, workers):
    path = file_of(out, name)
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            done = {k: v for k, v in json.load(f)["answers"].items() if not v["error"]}
    t, t0 = make(name), time.time()
    todo = [r for r in rows if r["row_id"] not in done]
    if name.startswith("claude") and todo:                 # one call first: a sign-in problem stops here
        a = t.translate(*(todo[0][k] for k in ("sentence", "A", "A_means", "B", "B_means")))
        if a.error:
            print(f"{name}: not run, {a.error}")
            return

    def save():
        os.makedirs(out, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump({"translator": name, "date": time.strftime("%Y-%m-%d %H:%M %Z"), "seconds": round(time.time() - t0),
                       "prompt_sha": hashlib.sha256((SYSTEM + json.dumps(SCHEMA)).encode()).hexdigest()[:16], "answers": done}, f, indent=1)
        os.replace(path + ".tmp", path)

    with ThreadPoolExecutor(workers if name.startswith("claude") else 1) as ex:
        for r, a in zip(todo, ex.map(lambda r: t.translate(r["sentence"], r["A"], r["A_means"], r["B"], r["B_means"]), todo)):
            done[r["row_id"]] = asdict(a)
            if len(done) % 10 == 0:
                save()                                     # a stopped run resumes
    save()
    print(f"{name}: {len(done)} rows, {sum(bool(v['error']) for v in done.values())} errors, {time.time() - t0:.0f} s", flush=True)


def indra_pairs(rows):
    out = {}
    for r in rows:
        A, B = names_for(r["A"], r["A_means"]), names_for(r["B"], r["B_means"])
        out[r["row_id"]] = [] if set(A) & set(B) else [(a, b) for a in A for b in B]
    return out


def ask_indra(rows, out):
    ind = Indra(os.path.join(out, "indra_cache.json"))
    pairs = sorted({p for ps in indra_pairs(rows).values() for p in ps})
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:                      # few at a time: a shared public service
        res = list(ex.map(lambda p: ind.ask(*p), pairs))
    ind.save()
    print(f"INDRA: {len(pairs)} name pairs, {sum('error' in x for x in res)} errors, {time.time() - t0:.0f} s")


def f3(x):
    return "-" if x is None else f"{x:.2f}"


def score(rows, out, signor=""):
    ind = Indra(os.path.join(out, "indra_cache.json"))
    pairs = indra_pairs(rows)
    V = {r["row_id"]: ({"state": "same gene", "sign": None} if not pairs[r["row_id"]] else
                       verdict([ind.c.get(f"{a}|{b}", {"error": "not asked"}) for a, b in pairs[r["row_id"]]], r["paper"])) for r in rows}
    files = sorted(f for f in os.listdir(out) if f.startswith("answers_"))
    yes = [r for r in rows if r["q1"] == "Yes"]
    L = [f"{len(rows)} labelled rows ({len(yes)} Yes). Human labels: link (Q1) and amount (Q2). Sign: rows where the human gave a direction.", "",
         "| Translator | Answered | Link accuracy | Link precision | Link recall | Amount accuracy | Sign agrees with human | Quote found in passage |", "|---" * 8 + "|",
         f"| always yes | {len(rows)} | {len(yes) / len(rows):.2f} | {len(yes) / len(rows):.2f} | 1.00 | {sum(gold_amount(r) == 'not stated' for r in rows) / len(rows):.2f} (always 'not stated') | - | - |"]
    keys = [("INDRA (weak evidence: mostly text mining; the same paper's evidence left out)", V)]
    if signor:
        S, name = Signor(signor), {}
        for r in rows:
            A, B = names_for(r["A"], r["A_means"]), names_for(r["B"], r["B_means"])
            name[r["row_id"]] = {"state": "same gene", "sign": None} if set(A) & set(B) else S.verdict(A, B)
        keys.insert(0, ("SIGNOR (gold standard: curated by people)", name))
    graded = []                                    # (label, [(row, sign)]) for the answer-key tables
    squash = lambda s: re.sub(r"\W+", "", s).lower()
    for fn in files:
        with open(os.path.join(out, fn)) as f:
            d = json.load(f)
        A = d["answers"]
        rs = [r for r in rows if r["row_id"] in A and not A[r["row_id"]]["error"]]
        a = lambda r: A[r["row_id"]]
        tp = sum(a(r)["link"] and r["q1"] == "Yes" for r in rs)
        said = sum(a(r)["link"] for r in rs)
        gy = sum(r["q1"] == "Yes" for r in rs)
        dirs = [r for r in rs if gold_amount(r) in ("increases", "decreases") and a(r)["sign"] is not None]
        ndir = sum(gold_amount(r) in ("increases", "decreases") for r in rs)
        q = [r for r in rs if a(r)["link"]]
        ok = sum(a(r)["sign"] == (gold_amount(r) == "increases") for r in dirs)
        L.append(f"| {d['translator']} | {len(rs)} | {sum(a(r)['link'] == (r['q1'] == 'Yes') for r in rs) / len(rs):.2f} | {f3(tp / said if said else None)} | "
                 f"{tp / gy:.2f} | {sum(a(r)['amount'] == gold_amount(r) for r in rs) / len(rs):.2f} | {ok}/{ndir} | "
                 f"{f3(sum(bool(squash(a(r)['quote'])) and squash(a(r)['quote']) in squash(r['sentence']) for r in q) / len(q) if q else None)} |")
        graded.append((d["translator"], [(r, a(r)["sign"]) for r in rs if a(r)["sign"] is not None]))
    graded.append(("*human labels with a direction*", [(r, gold_amount(r) == "increases") for r in yes if gold_amount(r) in ("increases", "decreases")]))
    graded.append(("*always 'activates', every row (baseline)*", [(r, True) for r in rows]))
    I = []
    for title, K in keys:
        I += ["", f"**{title}**, on each arrow reported with a sign:", "",
              "| Translator | Signed arrows | Supported | Opposite sign | Key has both signs or none | Not in key | Same gene | Error | Supported / (supported + opposite) | Inhibitions confirmed |", "|---" * 10 + "|"]
        n_inh = sum(v["sign"] is False for v in K.values())
        for lab, items in graded:
            g = [grade(sg, K[r["row_id"]]) for r, sg in items]
            c, o = g.count("supported"), g.count("opposite sign")
            inh = sum(x == "supported" and sg is False for x, (_, sg) in zip(g, items))
            I.append(f"| {lab} | {len(items)} | {c} | {o} | {g.count('found, sign not comparable')} | {g.count('not found')} | {g.count('same gene')} | "
                     f"{g.count('error')} | {f3(c / (c + o) if c + o else None)} | {inh} of {n_inh} |")
        I.append("")
        for lab in ("Yes", "No"):
            sub = [K[r["row_id"]]["state"] for r in rows if r["q1"] == lab and pairs[r["row_id"]]]
            I.append(f"- Holds some A -> B link for {sub.count('found')} of {len(sub)} rows the human labelled {lab} (same-gene rows left out).")
    text = "\n".join(L + I)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["translate", "indra", "score"])
    ap.add_argument("labels")
    ap.add_argument("--with", dest="names", nargs="*", default=["pattern"])
    ap.add_argument("--out", default="results/arrows")
    ap.add_argument("--signor", default="", help="score: SIGNOR table (TSV), the gold standard")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rows = rows_of(a.labels)
    if a.step == "translate":
        for n in a.names:
            translate(rows, n, a.out, a.workers)
    elif a.step == "indra":
        ask_indra(rows, a.out)
    else:
        score(rows, a.out, a.signor)


if __name__ == "__main__":
    main()
