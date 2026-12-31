# SPDX-License-Identifier: MIT
"""The self-contained reading and judging (genrule/pipeline.py). Made-up answers, no language model is run."""
import contextlib, io, json, os, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from genrule import pipeline as P
from genrule.sources import WORDS, Sources

TEXT = "Loss of PTEN increases  AKT1 activity."


class FakeQwen:
    def __init__(self, *claims):
        self.claims = [dict(zip(("regulator", "effect", "target"), c)) for c in claims]

    def complete(self, system, prompt, form):
        return {"arrows": self.claims}


class TestSetup(unittest.TestCase):
    def ollama(self, *models):
        """A stand-in for Ollama on this computer. Returns its address."""
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = json.dumps({"models": [{"name": m} for m in models]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_qwen_is_ready(self):
        self.assertEqual(P.qwen_problem(self.ollama("other:1b", "qwen3:8b")), "")

    def test_the_model_is_missing(self):
        self.assertIn("ollama pull qwen3:8b", P.qwen_problem(self.ollama("other:1b")))

    def test_ollama_is_missing(self):
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=P.urllib.error.URLError("refused")):
            told = P.qwen_problem()
        for part in ("https://ollama.com/download", "ollama pull qwen3:8b", "--without-qwen"):
            self.assertIn(part, told)

    def test_nothing_starts_without_qwen_unless_asked(self):
        with tempfile.TemporaryDirectory() as d:
            path, record = os.path.join(d, "s.txt"), os.path.join(d, "r.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(TEXT + "\n")
            with mock.patch.object(P, "qwen_problem", return_value="no Ollama"), mock.patch.object(P, "signed_in") as claude:
                with self.assertRaises(SystemExit) as e:
                    P.main([path, "--record", record])
            self.assertIn("Nothing was run", str(e.exception))
            claude.assert_not_called()
            self.assertFalse(os.path.exists(record))

    def test_check_runs_no_model(self):
        out = io.StringIO()
        with mock.patch.object(P, "qwen_problem", return_value=""), mock.patch.object(P, "signed_in", side_effect=SystemExit("not signed in")), \
                contextlib.redirect_stdout(out):
            P.main(["--check"])
        self.assertIn("optional): ready", out.getvalue())
        self.assertIn("not signed in", out.getvalue())


class TestReading(unittest.TestCase):
    def test_words(self):
        self.assertEqual(P.read_with_words("BRAF and MAP2K1 together activate ERK."), ["BRAF & MAP2K1 -> ERK"])

    def test_qwen_names_become_official(self):
        self.assertEqual(P.read_with_qwen("made up", FakeQwen(("MDM2", "inhibits", "p53"))), ["~MDM2 -> TP53"])

    def test_a_broken_answer_is_no_answer(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(P.read_with_qwen("made up", FakeQwen(("MDM2", "inhibits"))))

    def test_without_qwen(self):
        src = Sources()
        did = P.one("MDM2 inhibits TP53.", "", src, P.read_with_words, None,
                    lambda s, r: {"failed": None, "verdict": "accept", "answer": {"problem": "none", "reason": "", "quote": s}}, "q", "j")
        self.assertEqual((did["accept"], did["failed"], did["sentences read by Qwen"]), (1, 0, 0))
        self.assertEqual(src.of("~MDM2 -> TP53")[0]["readers"], [WORDS])


class TestJudge(unittest.TestCase):
    def test_the_question(self):
        q = P.question(TEXT, "~PTEN -> AKT1", {"AKT1": ["PKB"]})
        self.assertEqual(q, f"Text:\n{TEXT}\n\nRule:\nPTEN inhibits AKT1\n\nOther names of these genes:\n- PTEN: none listed\n- AKT1: PKB")

    def test_an_unsound_verdict_becomes_unsure(self):
        a = {"verdict": "accept", "problem": "none", "quote": "Loss of PTEN increases AKT1", "reason": ""}
        self.assertEqual(P.settle(a, TEXT), ("accept", ""))
        self.assertEqual(P.settle({**a, "quote": "PTEN blocks AKT1"}, TEXT)[0], "unsure")

    def test_the_gene_names_are_there(self):
        self.assertIn("p53", P.other_names()["TP53"])


class TestSameAsTheTestedScripts(unittest.TestCase):
    """The example record was made with examples/build_record.py. The same settings here mean the same models and instructions."""

    def test_the_example_record_is_reused(self):
        src = Sources(os.path.join(ROOT, "examples", "made_up_sources.jsonl"))
        qwen, judge = P.stamp(P.QWEN_MODEL, P.READ_SYSTEM, P.READ_FORM), P.stamp(P.JUDGE_MODEL, P.JUDGE_EFFORT, P.JUDGE_SYSTEM, P.JUDGE_FORM)
        self.assertTrue(src.was_read("MDM2 inhibits TP53.", P.QWEN, qwen))
        self.assertEqual(src.judged("~MDM2 -> TP53", "MDM2 inhibits TP53.", judge), "accept")
        self.assertEqual(sorted(src.accepted()), ["ATM -> TP53", "BRAF & MAP2K1 -> ERK", "~MDM2 -> TP53"])


if __name__ == "__main__":
    unittest.main()
