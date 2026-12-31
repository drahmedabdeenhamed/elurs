# SPDX-License-Identifier: MIT
"""The chat (genrule/ask.py) and its web address. The models are replaced by made-up answers; no model is run."""
import json, os, sys, tempfile, threading, unittest, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from genrule import web
from genrule.ask import AskError, Chat, Ollama, better_question, missed_changes, ollama_models
from genrule.sources import JUDGE, PERSON, Sources
from genrule.web import Server

AND, MDM2, ATM = "BRAF & MAP2K1 -> ERK", "~MDM2 -> TP53", "ATM -> TP53"
TEXT = {AND: "BRAF and MAP2K1 together activate ERK.", MDM2: "MDM2 inhibits TP53.", ATM: "TP53 is activated by ATM."}
ALL = ["ATM", "BRAF", "MAP2K1", "MDM2"]


def command(kind="what if", targets=(), on=(), off=(), unknown=()):
    return {"kind": kind, "targets": list(targets), "on": list(on), "off": list(off), "unknown": list(unknown)}


class FakeClaude:
    """Gives the made-up answers in turn and keeps what it was asked."""
    name = "Claude"

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def complete(self, system, prompt, schema):
        self.asked.append(prompt)
        got = self.answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got


def fake_ollama(test, *replies, models=(), can=("completion",), code=200):
    """A stand-in for Ollama on this computer. Returns its address and what it was asked."""
    replies, asked = list(replies), []

    class Handler(BaseHTTPRequestHandler):
        def give(self, value, status=200):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.give({"models": list(models)})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if code != 200:
                self.give({"error": "made up"}, code)
            elif self.path == "/api/show":
                self.give({"capabilities": list(can)})
            else:
                asked.append(body)
                got = replies.pop(0)
                self.give({"message": {"content": got if isinstance(got, str) else json.dumps(got)}})

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_address[1]}", asked


class WithRecord(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "sources.jsonl")
        self.src = Sources(self.path)
        for rule, text in TEXT.items():
            self.src.add(rule, text, paper="PMID 1")
            self.src.verdict(rule, text, JUDGE, "accept")


class TestEngine(WithRecord):
    def run_it(self, on=ALL, **kw):
        return Chat(self.path).run(command(**kw), on)

    def test_a_lost_gene(self):
        out = self.run_it(targets=["ERK"], off=["BRAF"])
        self.assertIn("ERK is OFF (it was ON before the change).", out["lines"])
        self.assertIn("The rule BRAF AND MAP2K1 -> ERK does not apply, because BRAF is off.", out["lines"])
        self.assertEqual(out["proof"][0]["sources"], [{"sentence": TEXT[AND], "papers": ["PMID 1"], "readers": ["word-based rules"],
                                                       "judge": "accept", "person": "not reviewed"}])

    def test_the_four_cases_of_the_manuscript(self):
        for off, erk, tp53 in (([], "ON", "ON"), (["BRAF"], "OFF", "ON"), (["ATM"], "ON", "OFF"), (["ATM", "MDM2"], "ON", "ON")):
            lines = "\n".join(self.run_it(targets=["ERK", "TP53"], off=off)["lines"])
            self.assertIn(f"ERK is {erk}", lines)
            self.assertIn(f"TP53 is {tp53}", lines)

    def test_without_a_target_it_lists_what_changes(self):
        lines = "\n".join(self.run_it(off=["ATM"])["lines"])
        self.assertIn("TP53 is OFF", lines)
        self.assertNotIn("ERK", lines)
        self.assertIn("No other gene changes.", self.run_it(off=["MDM2"])["lines"])

    def test_a_lost_gene_stays_off_whatever_the_rules_say(self):
        self.assertIn("ERK is OFF (it was ON before the change), because it was set that way.", self.run_it(targets=["ERK"], off=["ERK"])["lines"])

    def test_what_turns_it_on_and_what_it_acts_on(self):
        self.assertEqual(self.run_it(kind="turned on by", targets=["TP53"])["lines"], ["TP53 is on if (NOT MDM2) OR (ATM)."])
        self.assertEqual(self.run_it(kind="acts on", targets=["BRAF"])["lines"], ["BRAF is a condition of the rule BRAF AND MAP2K1 -> ERK."])

    def test_only_accepted_rules_count(self):
        self.src.add("EGFR -> KRAS", "EGFR activates KRAS.")
        self.src.verdict(ATM, TEXT[ATM], PERSON, "reject")
        chat = Chat(self.path)
        self.assertEqual({str(r) for r in chat.rules}, {AND, MDM2})
        self.assertEqual(chat.state()["waiting"], 2)

    def test_rules_the_engine_cannot_use_are_named(self):
        self.src.add("~TP53 -> X1", "TP53 inhibits X1.")
        self.src.verdict("~TP53 -> X1", "TP53 inhibits X1.", JUDGE, "accept")
        state = Chat(self.path).state()
        self.assertEqual([x["rule"] for x in state["left_out"]], ["NOT TP53 -> X1"])
        self.assertEqual(state["inputs"], ALL)


class TestAnswer(WithRecord):
    Q = "What happens to ERK if BRAF is lost?"

    def ask(self, *answers, question=Q, **kw):
        self.claude = FakeClaude(*answers)
        return Chat(self.path).answer(question, ALL, self.claude, **kw)

    def test_claude_words_what_the_engine_found(self):
        out = self.ask(command(targets=["erk"], off=["BRAF"]), {"answer": "ERK turns off, because BRAF is lost."})
        self.assertEqual((out["answer"], out["worded_by"]), ("ERK turns off, because BRAF is lost.", "Claude"))
        self.assertIn("ERK is OFF", self.claude.asked[1])
        self.assertEqual(len(out["proof"]), 1)

    def test_the_first_step_sees_names_but_no_rules(self):
        self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK is off."}, earlier=["Is TP53 on?"])
        self.assertIn("Known genes: ATM, BRAF, ERK, MAP2K1, MDM2, TP53", self.claude.asked[0])
        self.assertIn("Earlier question: Is TP53 on?", self.claude.asked[0])
        self.assertNotIn("->", self.claude.asked[0])

    def test_words_with_a_new_gene_are_not_shown(self):
        out = self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK turns off, but RAF1 may take over."})
        self.assertEqual(out["worded_by"], "engine")
        self.assertNotIn("RAF1", out["answer"])
        out = self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK turns off and so does TP53."})
        self.assertEqual(out["worded_by"], "engine")

    def test_the_engine_answers_alone_if_the_wording_fails(self):
        out = self.ask(command(targets=["ERK"], off=["BRAF"]), AskError("no answer"))
        self.assertEqual(out["worded_by"], "engine")
        self.assertIn("ERK is OFF", out["answer"])

    def test_a_repeated_question_is_not_shown(self):
        for said, want in (("What happens to ERK if BRAF is lost? ERK is off.", "ERK is off."), ("what happens to ERK if BRAF is lost?\n\nERK is off.", "ERK is off."),
                           ("ERK is off.", "ERK is off.")):
            self.assertEqual(self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": said})["answer"], want)
        self.assertEqual(self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": self.Q})["worded_by"], "engine")
        self.assertEqual(self.ask(command(targets=["ERK"]), {"answer": "ERK is on."}, question="ERK")["answer"], "ERK is on.")

    def test_a_missed_change_gives_a_warning_and_no_answer(self):
        text = "ERK is off because BRAF is lost."
        for got, understood in ((command("turned on by", ["ERK"]), "no change"), (command(on=["BRAF"], off=["ERK"]), "ERK is off and BRAF is on")):
            out = self.ask(got, question=text)                          # one made-up answer: the model is not asked to word anything
            self.assertIn("a change to BRAF, but Claude did not use it", out["warning"])
            self.assertIn(f"It understood: {understood}.", out["warning"])
            self.assertEqual((out["answer"], out["lines"], out["proof"], out["ask_instead"]), ("", [], [], self.Q))
        out = self.ask(command("turned on by", ["ERK"]), question=self.Q)      # the plain question was missed too
        self.assertEqual(out["ask_instead"], "")
        self.assertIn("Try another model.", out["warning"])
        out = self.ask(command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK is off."})
        self.assertEqual((out["warning"], out["ask_instead"], out["answer"]), ("", "", "ERK is off."))

    def test_the_question_to_ask_instead(self):
        genes = ["ATM", "BRAF", "ERK", "MAP2K1", "MDM2", "TP53"]
        for text, want in (("BRAF loss.", "What happens if BRAF is lost?"),
                           ("ERK drops as BRAF and MAP2K1 are lost", "What happens to ERK if BRAF and MAP2K1 are lost?"),
                           ("TP53 with ATM deleted and once MDM2 is on", "What happens to TP53 if ATM is lost and MDM2 is on?"),
                           ("MDM2 is on, and TP53?", "What happens to TP53 if MDM2 is on?")):
            with self.subTest(text):
                self.assertEqual(better_question(text, [{"gene": "MDM2", "to": "on"}], genes), want)

    def test_which_changes_count_as_missed(self):
        genes, erk, why = ["ATM", "BRAF", "ERK", "MAP2K1", "MDM2", "TP53"], command(targets=["ERK"]), command("turned on by", ["ERK"])
        for question, got, want in (
                ("What happens to ERK if BRAF is lost?", erk, ["BRAF"]), ("ERK after loss of braf?", erk, ["BRAF"]), ("ERK without BRAF?", erk, ["BRAF"]),
                ("Is ERK on if we knock out BRAF?", erk, ["BRAF"]), ("ERK, if BRAF and MAP2K1 are both lost?", command(targets=["ERK"], off=["BRAF"]), ["MAP2K1"]),
                ("What if BRAF is off?", command(targets=["BRAF"]), ["BRAF"]), ("What if BRAF is lost?", command(targets=["ERK"], on=["BRAF"]), ["BRAF"]),
                ("And TP53 if MDM2 is on?", command(targets=["TP53"]), ["MDM2"]),
                # no change is named, or it was used
                ("Is ERK off if BRAF is lost?", command(targets=["ERK"], off=["BRAF"]), []), ("Why is ERK off?", why, []), ("ERK is off. Why?", why, []),
                ("What if BRAF is not lost?", erk, []), ("What is the effect of BRAF on ERK?", erk, []),
                ("Is it true that TP53 is activated by ATM?", command("turned on by", ["TP53"]), []), ("Does MDM2 inhibit TP53?", command("acts on", ["MDM2"]), [])):
            with self.subTest(question):
                self.assertEqual([x["gene"] for x in missed_changes(question, got, genes, [])], want)
        self.assertEqual(missed_changes("And TP53 if MDM2 is on?", command(targets=["TP53"]), genes, ["MDM2"]), [])      # it was on already

    def test_no_rule_no_answer(self):
        for got, want in ((command(targets=["ERK"], unknown=["EGFR"]), "No accepted rule mentions EGFR"),
                          (command(targets=["KRAS"]), "No accepted rule mentions KRAS"),
                          (command(kind="none"), "No rule answers this."), (command(), "No rule answers this.")):
            out = self.ask(got)
            self.assertTrue(out["answer"].startswith(want), out["answer"])
            self.assertEqual((out["proof"], len(self.claude.asked)), ([], 1))

    def test_an_empty_record_asks_nobody(self):
        claude = FakeClaude()
        self.assertIn("no accepted rules", Chat().answer(self.Q, [], claude)["answer"])
        self.assertEqual(claude.asked, [])


class TestOllama(WithRecord):
    Q = "What happens to ERK if BRAF is lost?"

    def test_an_open_model_answers_with_the_same_proof(self):
        url, asked = fake_ollama(self, command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK turns off."}, can=("completion", "thinking"))
        out = Chat(self.path).answer(self.Q, ALL, Ollama("made-up:8b", url))
        self.assertEqual((out["answer"], out["worded_by"]), ("ERK turns off.", "made-up:8b"))
        self.assertEqual(out["proof"], Chat(self.path).run(command(targets=["ERK"], off=["BRAF"]), ALL)["proof"])
        self.assertEqual([(a["model"], a["think"]) for a in asked], [("made-up:8b", False)] * 2)

    def test_a_model_without_thinking_is_not_sent_the_switch(self):
        url, asked = fake_ollama(self, command(kind="none"))
        Chat(self.path).answer(self.Q, ALL, Ollama("made-up:8b", url))
        self.assertNotIn("think", asked[0])

    def test_problems_are_told(self):
        for kw, replies, want in (({"code": 404}, (), "ollama pull made-up:8b"), ({"code": 500}, (), "error 500"), ({}, ("not JSON",), "no usable answer")):
            url, _ = fake_ollama(self, *replies, **kw)
            with self.assertRaises(AskError) as e:
                Chat(self.path).answer(self.Q, ALL, Ollama("made-up:8b", url))
            self.assertIn(want, str(e.exception))
        with mock.patch("genrule.ask.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with self.assertRaises(AskError) as e:
                Ollama("made-up:8b").complete("", "", {})
            self.assertIn("Open Ollama", str(e.exception))
            self.assertIsNone(ollama_models())

    def test_only_models_that_chat_on_this_computer_are_offered(self):
        url, _ = fake_ollama(self, models=[{"name": "qwen3:8b"}, {"name": "gemma2:9b", "details": {"family": "gemma2"}}, {"name": "nomic-embed-text:latest"},
                                           {"name": "all-minilm:latest", "details": {"family": "bert"}}, {"name": "big:120b-cloud"},
                                           {"name": "far:latest", "remote_host": "https://ollama.com"}])
        self.assertEqual(ollama_models(url), ["gemma2:9b", "qwen3:8b"])


class TestWeb(WithRecord):
    def setUp(self):
        super().setUp()
        self.server = Server(0, self.path)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def post(self, path, body, **headers):
        """(status code, answer)"""
        url = f"http://127.0.0.1:{self.server.server_address[1]}{path}"
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                # a refused request (403) is closed before its body is read, so its answer may be cut off
                return e.code, None if e.code == 403 else json.loads(e.read())

    def test_state_and_answer(self):
        code, state = self.post("/api/chat/state", {})
        self.assertEqual((code, state["rules"], state["inputs"]), (200, 3, ALL))
        self.server.claude = FakeClaude(command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK is off."})
        code, out = self.post("/api/chat", {"question": "And ERK without BRAF?", "on": ALL, "earlier": []})
        self.assertEqual((code, out["answer"], out["proof"][0]["sources"][0]["sentence"]), (200, "ERK is off.", TEXT[AND]))

    def test_the_models_to_choose_from(self):
        for found, state, names in ((["qwen3:8b"], "ready", ["Claude", "qwen3:8b"]), ([], "empty", ["Claude"]), (None, "missing", ["Claude"])):
            with mock.patch.object(web, "ollama_models", return_value=found), mock.patch.object(web.shutil, "which", return_value=None):
                code, out = self.post("/api/chat/models", {})
            self.assertEqual((code, out["ollama"], [m["name"] for m in out["models"]]), (200, state, names))
            self.assertFalse(out["models"][0]["ready"])

    def test_the_chosen_model_is_used(self):
        self.server.ollama, asked = fake_ollama(self, command(targets=["ERK"], off=["BRAF"]), {"answer": "ERK is off."})
        self.server.claude = FakeClaude()
        code, out = self.post("/api/chat", {"question": "ERK without BRAF?", "on": ALL, "model": "ollama:made-up:8b"})
        self.assertEqual((code, out["worded_by"], len(asked), self.server.claude.asked), (200, "made-up:8b", 2, []))
        for wrong in ("ollama:", "gpt", 5):
            self.assertEqual(self.post("/api/chat", {"question": "ERK?", "on": ALL, "model": wrong})[0], 400)

    def test_new_verdicts_count_at_once(self):
        self.src.verdict(ATM, TEXT[ATM], PERSON, "reject")
        self.assertEqual(self.post("/api/chat/state", {})[1]["rules"], 2)

    def test_problems_are_told(self):
        self.assertEqual(self.post("/api/chat", {"question": " "})[0], 400)
        self.assertEqual(self.post("/api/chat", {"question": "ERK?", "on": "BRAF"})[0], 400)
        self.assertEqual(self.post("/api/chat", [])[0], 400)
        self.assertEqual(self.post("/api/chat/state", {}, Origin="http://evil.example")[0], 403)
        self.server.claude = FakeClaude(AskError("Claude Code is not signed in"))
        self.assertEqual(self.post("/api/chat", {"question": "ERK?", "on": []}), (502, {"error": "Claude Code is not signed in"}))


if __name__ == "__main__":
    unittest.main()
