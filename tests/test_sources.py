# SPDX-License-Identifier: MIT
"""The source record (genrule/sources.py) in the chat, the web page and genrule/pipeline.py. Made-up verdicts, no model is run."""
import json, os, sys, tempfile, threading, unittest, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "examples")]
from genrule import pipeline as B
from genrule.chat import Session
from genrule.sources import JUDGE, PERSON, WORDS, Sources
from genrule.web import Server

M, MDM2 = "~MDM2 -> TP53", "MDM2 inhibits TP53."


class WithFile(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = os.path.join(self.folder.name, "new", "sources.jsonl")

    def lines(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f]


class TestRecord(WithFile):
    def test_saved_and_read_again(self):
        s = Sources(self.path)
        s.add(M, MDM2, paper="PMID 1")
        s.add(M, MDM2, reader="Qwen3 8B")
        s.verdict(M, MDM2, JUDGE, "accept", settings="v1")
        for x in (s, Sources(self.path)):
            got = x.of(M)
            self.assertEqual(len(got), 1)
            self.assertEqual((got[0]["sentence"], got[0]["papers"], got[0]["readers"], got[0]["status"]),
                             (MDM2, ["PMID 1"], [WORDS, "Qwen3 8B"], "accept"))
        self.assertIn("date", self.lines()[0])

    def test_nothing_is_written_twice(self):
        s = Sources(self.path)
        s.add("B & A -> C", "A and B together activate C.")
        s.add("A & B -> C", "A and  B together activate C.")
        self.assertEqual(len(self.lines()), 1)

    def test_the_person_counts_over_the_judge(self):
        s = Sources()
        s.add(M, MDM2)
        self.assertEqual(s.of(M)[0]["status"], "not judged")
        s.verdict(M, MDM2, PERSON, "reject")
        s.verdict(M, MDM2, JUDGE, "accept")
        self.assertEqual(s.of(M)[0]["status"], "reject")
        with self.assertRaises(ValueError):
            s.verdict(M, MDM2, JUDGE, "maybe")

    def test_a_new_reading_replaces_the_old_one_of_that_reader(self):
        s = Sources()
        s.add_read("text", "Qwen3 8B", "v1", ["A -> B", "C -> D"])
        s.add_read("text", WORDS, "v1", ["A -> B"])
        s.add_read("text", "Qwen3 8B", "v2", ["C -> D"])
        self.assertEqual(s.of("A -> B")[0]["readers"], [WORDS])
        self.assertTrue(s.was_read("text", "Qwen3 8B", "v2"))
        self.assertFalse(s.was_read("text", "Qwen3 8B", "v1"))

    def test_a_broken_line_stops_with_its_number(self):
        Sources(self.path).add(M, MDM2)
        with open(self.path, "a") as f:
            f.write("{broken\n")
        with self.assertRaises(SystemExit) as e:
            Sources(self.path)
        self.assertIn("line 2", str(e.exception))


class TestChat(WithFile):
    def test_an_answer_leads_to_its_sentences(self):
        s = Session()
        for line in ("evidence: " + MDM2, "add all", "evidence: TP53 is inhibited by MDM2.", "add all"):
            s.handle(line)
        self.assertEqual(len(s.rules), 1)
        s.handle("why TP53?")
        out = s.handle("1")
        self.assertIn(f'source: "{MDM2}"', out)
        self.assertIn('source: "TP53 is inhibited by MDM2."', out)
        self.assertIn("read by: word-based rules", out)

    def test_together_is_one_rule(self):
        s = Session()
        self.assertIn("rule: AKT & MTOR -> RPS6KB1", s.handle("evidence: AKT and MTOR together activate S6K1."))
        s.handle("add all")
        self.assertEqual([str(r) for r in s.rules], ["AKT & MTOR -> RPS6KB1"])

    def test_the_source_survives_save_and_load(self):
        rules = os.path.join(self.folder.name, "kept.rules")
        s = Session(self.path)
        for line in ("evidence: " + MDM2, "add all", "save " + rules):
            s.handle(line)
        s = Session(self.path)
        s.handle("load " + rules)
        s.handle("why TP53?")
        self.assertIn(f'source: "{MDM2}"', s.handle("1"))

    def test_without_a_file_nothing_is_written(self):
        s = Session()
        s.handle("evidence: " + MDM2)
        s.handle("add all")
        self.assertIsNone(s.sources.path)
        self.assertFalse(os.path.exists(self.path))


class TestWeb(unittest.TestCase):
    def setUp(self):
        self.server = Server(0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/api/session"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def post(self, **body):
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())["answers"]

    def test_rules_from_the_page_keep_their_sentence(self):
        self.assertTrue(self.post(texts=[M], sentences=["evidence: " + MDM2])[0].startswith("Rule 1 added"))
        self.assertIn(f'source: "{MDM2}"', self.post(texts=["why TP53?", "1"])[1])

    def test_a_typed_rule_has_no_sentence(self):
        self.assertTrue(self.post(texts=["a -> b"], sentences=["a -> b"])[0].startswith("Rule 1 added (you)"))
        self.assertEqual(self.server.session.sources.of("a -> b"), [])

    def test_sentences_must_match_the_texts(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post(texts=[M], sentences=[])
        e.exception.close()
        self.assertEqual(e.exception.code, 400)


class TestBuild(WithFile):
    TEXT = "BRAF and MAP2K1 together activate ERK."
    AND, ONE, TWO = "BRAF & MAP2K1 -> ERK", "BRAF -> ERK", "MAP2K1 -> ERK"

    def run_one(self, src, answers, settings="v1"):
        """Judge self.TEXT with made-up verdicts. Returns (what was done, the rules that the judge was asked about)."""
        asked = []

        def judge(sentence, rule):
            asked.append(rule)
            return {"failed": None, "verdict": answers[rule], "answer": {"problem": "none", "reason": "made up", "quote": ""}}
        did = B.one(self.TEXT, "PMID 1", src, lambda s: [self.AND], lambda s: [self.ONE, self.TWO], judge, "q1", settings)
        return did, asked

    def status(self, src):
        return [src.of(r)[0]["status"] for r in (self.AND, self.ONE, self.TWO)]

    def test_an_accepted_and_rule_covers_the_single_rules(self):
        src = Sources(self.path)
        did, asked = self.run_one(src, {self.AND: "accept"})
        self.assertEqual(asked, [self.AND])
        self.assertEqual(self.status(src), ["accept", "covered", "covered"])
        self.assertEqual(src.of(self.AND)[0]["papers"], ["PMID 1"])

    def test_the_second_run_asks_nothing_and_writes_nothing(self):
        self.run_one(Sources(self.path), {self.AND: "accept"})
        before = self.lines()
        did, asked = self.run_one(Sources(self.path), {})
        self.assertEqual((asked, did["sentences reused"], did["verdicts reused"]), ([], 1, 1))
        self.assertEqual(self.lines(), before)

    def test_new_instructions_are_judged_again(self):
        src = Sources(self.path)
        self.run_one(src, {self.AND: "accept"})
        did, asked = self.run_one(src, {self.AND: "reject", self.ONE: "accept", self.TWO: "unsure"}, "v2")
        self.assertEqual(asked, [self.AND, self.ONE, self.TWO])
        self.assertEqual(self.status(src), ["reject", "accept", "unsure"])

    def test_a_failed_answer_is_not_saved(self):
        src = Sources(self.path)
        did = B.one(MDM2, "", src, lambda s: [M], lambda s: None, lambda s, r: {"failed": "cut off"}, "q1", "v1")
        self.assertEqual(did["failed"], 2)
        self.assertEqual(src.of(M)[0]["status"], "not judged")
        self.assertFalse(src.was_read(MDM2, B.QWEN, "q1"))

    def test_only_the_same_sign_and_target_are_covered(self):
        for rule, want in ((self.ONE, self.AND), ("~BRAF -> ERK", ""), ("BRAF -> TP53", ""), (self.AND, "")):
            self.assertEqual(B.covered(rule, [self.AND]), want)


if __name__ == "__main__":
    unittest.main()
