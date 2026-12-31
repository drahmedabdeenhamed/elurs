# SPDX-License-Identifier: MIT
"""From sentences to judged rules, with every source kept. The public, self-contained version: it needs only this package.

    python3 -m genrule.pipeline --check                      see what is ready on this computer and how to add what is missing
    python3 -m genrule.pipeline my_sentences.csv             read, judge and save in log/sources.jsonl
    python3 -m genrule.pipeline my_sentences.csv --without-qwen
    python3 -m genrule.web                                   ask questions about the accepted rules

The file: .csv with a column 'sentence' and, if known, 'paper' (such as a PubMed ID); or .txt with one sentence per line.
Reading: the word-based rules (no language model) and Qwen3 8B, which runs on this computer through Ollama.
Judging: Claude, through Claude Code and its sign-in on this computer, never an API key.
When the judge accepts an AND rule of the word-based rules, Qwen's single rules for the same genes and target are marked
'covered' and not judged. Everything is saved at once in the record (genrule/sources.py), so a stopped run goes on where it
was. Qwen and Claude are asked again only if the model or its instructions changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter

from .ask import Claude
from .bulk import _spell, read_one
from .lexicon import load as gene_names, nodes_for
from .literature import atom, normalize
from .sources import DEFAULT, JUDGE, WORDS, Sources
from .translate import OllamaBackend

QWEN, QWEN_MODEL = "Qwen3 8B", "qwen3:8b"
OLLAMA = "http://localhost:11434"
JUDGE_MODEL, JUDGE_EFFORT = "claude-opus-5-6", "medium"
OTHER_NAMES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon", "other_names.json")
NO_OLLAMA = """Ollama, the free program that runs Qwen3 8B on your computer, does not answer at {url}.
  1. Install it from https://ollama.com/download and open it (Linux: run  ollama serve).
  2. Get the model once:  ollama pull {model}
  3. Check again:  python3 -m genrule.pipeline --check
Or go on without Qwen: add --without-qwen"""
NO_MODEL = """Ollama runs, but the model is not there yet. Get it once:  ollama pull {model}
Or go on without Qwen: add --without-qwen"""


# ---------------------------------------------------------------- reading with Qwen

READ_SYSTEM = """You read a short text from a scientific paper and list every effect of one gene or protein on another that the text states.

Answer from the text alone. Do not add effects you know from elsewhere.

regulator: the gene or protein that acts. target: the gene or protein acted upon. Give the official human gene symbol if you know it, otherwise the name as written.
effect: "activates" if more regulator means more or more active target; "inhibits" if more regulator means less or less active target. Reason from the perturbation: if losing or blocking the regulator raises the target, the regulator inhibits it.

Leave out: pairs that are only listed together, bound or correlated; effects whose direction the text does not state, such as phosphorylation with no stated outcome; drugs, cell types and processes. If nothing is left, return an empty list."""
CLAIM = {"type": "object", "additionalProperties": False, "required": ["regulator", "target", "effect"],
         "properties": {"regulator": {"type": "string"}, "target": {"type": "string"},
                        "effect": {"type": "string", "enum": ["activates", "inhibits"]}}}
READ_FORM = {"type": "object", "additionalProperties": False, "required": ["arrows"],
          "properties": {"arrows": {"type": "array", "items": CLAIM}}}


def _genes(name):
    """'p53' -> ['TP53'], 'SMAD2/3' -> ['SMAD2', 'SMAD3']; a name the lookup does not know stays as written."""
    if gene_names()["exact"].get(name) == [name]:               # already an official symbol
        return [name]
    return [n.id for n in nodes_for(_spell(name))] or [name.replace("->", " ").strip()]


def qwen_problem(url: str = OLLAMA) -> str:
    """'' if Qwen can be used, or what to do. No model is run."""
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=10) as r:
            have = [m.get("name") for m in json.loads(r.read()).get("models") or []]
    except (OSError, ValueError):                                 # URLError is an OSError
        return NO_OLLAMA.format(url=url, model=QWEN_MODEL)
    return "" if QWEN_MODEL in have else NO_MODEL.format(model=QWEN_MODEL)


def read_with_words(sentence):
    return [r["rule"] for r in read_one(sentence, "literature")["rules"] if r["status"] != "left out"]


def read_with_qwen(sentence, model):
    """The rules Qwen found, or None if it gave no usable answer."""
    try:
        claims = model.complete(READ_SYSTEM, "Text:\n" + sentence, READ_FORM)["arrows"]
        pairs = [(x["effect"], atom(s), atom(t)) for x in claims for s in _genes(x["regulator"]) for t in _genes(x["target"])]
    except urllib.error.URLError as e:
        sys.exit(f"\nOllama did not answer: {e}. Finished work is saved. Start Ollama and run the same command again.")
    except (ValueError, KeyError, TypeError) as e:
        print(f"\n  Qwen gave no usable answer ({type(e).__name__}): {sentence}", file=sys.stderr)
        return None
    return [("" if effect == "activates" else "~") + f"{s} -> {t}" for effect, s, t in pairs if s and t and s != t]


# ---------------------------------------------------------------- judging with Claude

JUDGE_VERDICTS = ("accept", "reject", "unsure")
PROBLEMS = ("none", "wrong sign", "wrong direction", "wrong gene", "not stated", "wrong AND/OR")
JUDGE_SYSTEM = """You check one rule against one short text from a scientific paper. The rule may be right or wrong.

Judge only what the text says. Do not use what you know about these genes from elsewhere, even if you are sure of it.

"A activates B" means that more A gives more, or more active, B. "A inhibits B" means that more A gives less, or less active, B. The effect may be direct or go through other steps. Reason from the perturbation: if losing or blocking A raises B, then A inhibits B.

Gene names: the text may use another name for a gene than the rule does. Other names are listed under the rule. If the text names a family or a complex that the gene belongs to, that counts as the gene.

verdict:
- "accept": the text states every part of the rule: the genes, who acts on whom, and the sign.
- "reject": the text contradicts the rule, or does not state it.
- "unsure": the text can fairly be read both ways.

problem, the main one:
- "none": only with "accept", or with "unsure" when no single problem stands out.
- "wrong sign": the text states the opposite effect.
- "wrong direction": the text states that the second gene acts on the first.
- "wrong gene": the text states this effect for another gene.
- "not stated": the genes are only listed together, bound or correlated, or the outcome is not stated, such as a phosphorylation with no stated effect.
- "wrong AND/OR": only for a rule with several conditions. "All are needed" is right if the text says that the genes act together, as in "A and B together activate C", that both are required, or that one gene alone is not enough. It is wrong if the text only lists the genes, as in "A and B activate C".

quote: one unbroken piece of the text, copied exactly, that best supports or contradicts the rule. Do not shorten it with dots or join two pieces. Leave it empty only if the text says nothing about the rule.
reason: one short sentence in plain words."""
JUDGE_FORM = {"type": "object", "additionalProperties": False, "required": ["verdict", "problem", "quote", "reason"],
          "properties": {"verdict": {"type": "string", "enum": list(JUDGE_VERDICTS)}, "problem": {"type": "string", "enum": list(PROBLEMS)},
                         "quote": {"type": "string"}, "reason": {"type": "string"}}}


def parts(rule):
    """'A & ~B -> C' -> ([('A', True), ('B', False)], 'C')"""
    body, head = rule.split(" -> ")
    return [(x.strip().lstrip("~").strip(), not x.strip().startswith("~")) for x in body.split(" & ")], head.strip()


def in_words(rule):
    body, head = parts(rule)
    if len(body) == 1:
        gene, on = body[0]
        return f"{gene} {'activates' if on else 'inhibits'} {head}"
    said = " and ".join(f"{g} is {'on' if on else 'off'}" for g, on in body)
    return f"{head} is on when {said}. All of these conditions are needed"


def other_names(path=OTHER_NAMES):
    """{official symbol: its other short names and its full name}, from HGNC, the official list of human gene names."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def question(text, rule, names):
    body, head = parts(rule)
    genes = list(dict.fromkeys([g for g, _ in body] + [head]))
    called = [f"- {g}: {', '.join(names.get(g, [])) or 'none listed'}" for g in genes]
    return f"Text:\n{text}\n\nRule:\n{in_words(rule)}\n\nOther names of these genes:\n" + "\n".join(called)


def flat(text):
    return " ".join(normalize(text).split())


def settle(answer, text):
    """(final verdict, why code changed it or ''). Code only ever moves a verdict to 'unsure', never to accept or reject."""
    verdict, problem, quote = answer["verdict"], answer["problem"], flat(answer["quote"])
    if quote and quote not in flat(text):
        why = "the quote is not in the text"
    elif verdict == "accept" and not quote:
        why = "accepted without a quote"
    elif verdict == "accept" and problem != "none":
        why = "accepted, but names a problem"
    elif verdict == "reject" and problem == "none":
        why = "rejected, but names no problem"
    else:
        return verdict, ""
    return ("unsure", why) if verdict != "unsure" else (verdict, "")


def valid(a):
    return (isinstance(a, dict) and a.get("verdict") in JUDGE_VERDICTS and a.get("problem") in PROBLEMS
            and isinstance(a.get("quote"), str) and isinstance(a.get("reason"), str))


def understand(out, text):
    """One reply of `claude -p` as a saved answer. Stops the script if the reply says nothing about the rule."""
    others = [m for m in out.get("modelUsage") or {} if not m.startswith((JUDGE_MODEL, "claude-haiku"))]    # Haiku: Claude Code's own small jobs
    if others:
        sys.exit(f"\nAnother model took part: {', '.join(others)}. Finished answers are saved.")
    got = {"answer": None, "verdict": None, "changed": "", "failed": None, "cost": out.get("total_cost_usd")}
    end, kind = out.get("stop_reason"), out.get("subtype")
    if end in ("refusal", "max_tokens"):
        got["failed"] = {"refusal": "declined", "max_tokens": "cut off"}[end]
    elif kind == "error_max_structured_output_retries":
        got["failed"] = "not in the asked form"
    elif out.get("is_error") or kind != "success":
        sys.exit(f"\nClaude Code stopped: {str(out.get('result') or out.get('errors') or kind)[:400]}\n"
                 "Finished answers are saved. Run the same command again to go on.")
    elif not valid(out.get("structured_output")):
        got["failed"] = "not in the asked form"
    else:
        got["answer"] = out["structured_output"]
        got["verdict"], got["changed"] = settle(got["answer"], text)
    return got


def signed_in():
    """The path of Claude Code. Stops unless it is signed in with a Claude plan. No model is used here."""
    exe = shutil.which("claude")
    if not exe:
        sys.exit("Claude Code was not found. Install it first: https://code.claude.com/docs/en/setup")
    p = subprocess.run([exe, "auth", "status"], capture_output=True, encoding="utf-8", timeout=60, env=Claude._env())
    try:
        s = json.loads(p.stdout)
    except json.JSONDecodeError:
        sys.exit(f"Could not read the sign-in state: {(p.stderr or p.stdout).strip()[:300]}. Nothing was run.")
    if not s.get("loggedIn") or s.get("authMethod") not in ("claude.ai", "oauth_token"):
        sys.exit(f"Claude Code is not signed in with a Claude plan (it says: {s.get('authMethod')}). Run: claude auth login\nNothing was run.")
    print(f"signed in with {s['authMethod']}, plan: {s.get('subscriptionType') or 'not stated'}")
    return exe


def ask_judge(exe, folder, text, rule, names):
    args = ["-p", "--model", JUDGE_MODEL, "--effort", JUDGE_EFFORT, "--system-prompt", JUDGE_SYSTEM, "--json-schema", json.dumps(JUDGE_FORM), "--tools", "",
            "--setting-sources", "", "--settings", '{"switchModelsOnFlag": false}',        # a declined text must not go to another model
            "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    try:
        p = subprocess.run([exe, *args], input=question(text, rule, names), capture_output=True, encoding="utf-8", timeout=300,
                           cwd=folder, env=Claude._env())
    except subprocess.TimeoutExpired:
        sys.exit("\nNo answer within 300 seconds. Finished answers are saved. Run the same command again to go on.")
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        out = None
    if not isinstance(out, dict):
        sys.exit(f"\nClaude Code gave no result: {(p.stderr or p.stdout or 'no output').strip()[:400]}\nFinished answers are saved.")
    return understand(out, text)


# ---------------------------------------------------------------- one sentence after another

def stamp(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def load(path):
    """[(sentence, paper)] from a .csv or .txt file."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        if path.lower().endswith(".csv"):
            table = csv.DictReader(f)
            if "sentence" not in (table.fieldnames or []):
                sys.exit(f"{path} has no column 'sentence' (columns: {', '.join(table.fieldnames or [])}). Nothing was run.")
            rows = [((r["sentence"] or "").strip(), (r.get("paper") or "").strip()) for r in table]
        else:
            rows = [(line.strip(), "") for line in f if not line.startswith("#")]
    return [r for r in rows if r[0]]


def covered(rule, and_rules):
    """The AND rule for the same target that already holds this single condition, or ''."""
    body, head = rule.split(" -> ")
    return "" if " & " in body else next((r for r in and_rules if r.split(" -> ")[1] == head and body in r.split(" -> ")[0].split(" & ")), "")


def one(sentence, paper, src, words, qwen, judge, qwen_settings, judge_settings):
    """Read and judge one sentence. words, qwen: sentence -> rules (qwen: None if it gave no usable answer; without Qwen, qwen itself is None). judge: (sentence, rule) -> answer of ask_judge.
    Returns what was done, as a Counter."""
    did = Counter()
    found = words(sentence)                                       # quick and always the same, so it is simply read again
    if not src.was_read(sentence, WORDS, stamp(found)):
        src.add_read(sentence, WORDS, stamp(found), found, paper)
    if qwen is None:
        pass
    elif src.was_read(sentence, QWEN, qwen_settings):
        did["sentences reused"] += 1
    else:
        answer = qwen(sentence)
        if answer is None:                                        # nothing is saved, so the next run asks again
            did["failed"] += 1
        else:
            src.add_read(sentence, QWEN, qwen_settings, answer, paper)
            did["sentences read by Qwen"] += 1
    src.add_paper(sentence, paper)
    mine = src.rules_in(sentence, WORDS)
    both = []                                                     # accepted AND rules of the word-based rules
    for rule in mine + [r for r in src.rules_in(sentence, QWEN) if r not in mine]:
        by = covered(rule, both) if rule not in mine else ""
        if by:
            if src.judged(rule, sentence, judge_settings) != "covered":
                src.verdict(rule, sentence, JUDGE, "covered", reason=f"covered by {by}", settings=judge_settings)
            did["covered"] += 1
            continue
        verdict = src.judged(rule, sentence, judge_settings)
        if verdict in ("", "covered"):
            got = judge(sentence, rule)
            if got["failed"]:
                did["failed"] += 1
                print(f"\n  not judged ({got['failed']}): {rule}", file=sys.stderr)
                continue
            verdict, a = got["verdict"], got["answer"]
            src.verdict(rule, sentence, JUDGE, verdict, a["problem"], a["reason"], a["quote"], judge_settings)
            did["judged now"] += 1
        else:
            did["verdicts reused"] += 1
        did[verdict] += 1
        if verdict == "accept" and rule in mine and " & " in rule:
            both.append(rule)
    return did


def check(url: str = OLLAMA) -> None:
    """Say what is ready. No model is run."""
    print("Word-based rules, engine and web page: ready")
    print("\nQwen3 8B (second reader, optional): " + (qwen_problem(url) or "ready"))
    print("\nClaude (judge and chat): ", end="", flush=True)
    try:
        signed_in()
    except SystemExit as e:
        print(e)
    else:
        print("ready")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python3 -m genrule.pipeline", description="Read sentences, judge their rules and keep the sources.")
    ap.add_argument("sentences", nargs="?", help=".csv with a column 'sentence' (and 'paper'), or .txt with one sentence per line")
    ap.add_argument("--record", default=DEFAULT, help="file that keeps the sources (%(default)s)")
    ap.add_argument("--without-qwen", action="store_true", help="read with the word-based rules only")
    ap.add_argument("--ollama", default=OLLAMA, metavar="URL", help="where Ollama runs (%(default)s)")
    ap.add_argument("--check", action="store_true", help="only say what is ready on this computer")
    a = ap.parse_args(argv)
    url = a.ollama.rstrip("/")
    if a.check:
        return check(url)
    if not a.sentences:
        ap.error("give a file with sentences, or --check")
    rows = load(a.sentences)
    problem = "" if a.without_qwen else qwen_problem(url)
    if problem:
        sys.exit(problem + "\nNothing was run.")
    src, exe, names = Sources(a.record), signed_in(), other_names()
    model = OllamaBackend(QWEN_MODEL, url=url, think=False)
    qwen = None if a.without_qwen else (lambda s: read_with_qwen(s, model))
    did = Counter()
    with tempfile.TemporaryDirectory() as empty:                  # Claude starts in an empty folder, so it finds no project files
        for n, (sentence, paper) in enumerate(rows, 1):
            print(f"\r{n} of {len(rows)} sentences   ", end="", file=sys.stderr, flush=True)
            did += one(sentence, paper, src, read_with_words, qwen, lambda s, r: ask_judge(exe, empty, s, r, names),
                       stamp(QWEN_MODEL, READ_SYSTEM, READ_FORM), stamp(JUDGE_MODEL, JUDGE_EFFORT, JUDGE_SYSTEM, JUDGE_FORM))
    print(file=sys.stderr)
    for sentence in dict.fromkeys(s for s, _ in rows):
        print("\n" + sentence)
        for rule in src.rules_in(sentence):
            x = next(x for x in src.of(rule) if x["sentence"] == " ".join(sentence.split()))
            print(f"  {rule:32}{x['status']:12}read by {', '.join(x['readers'])}")
    print("\n" + ", ".join(f"{k}: {did[k]}" for k in ("sentences read by Qwen", "sentences reused", "judged now", "verdicts reused",
                                                       "accept", "reject", "unsure", "covered", "failed")))
    print(f"Saved in {a.record}\nAsk questions about the accepted rules:  python3 -m genrule.web --record {a.record}")


if __name__ == "__main__":
    main()
