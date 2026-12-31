# SPDX-License-Identifier: MIT
import json, os, sys, threading, unittest, urllib.error, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from genrule.bulk import read_one, read_texts
from genrule.web import Server


class TestBulk(unittest.TestCase):
    def test_a_bad_text_does_not_stop_the_rest(self):
        rows = list(read_texts(["If IL6 is high then CRP is high", "nothing to see", "", "Smoking causes cough"]))
        self.assertEqual([r["status"] for r in rows], ["read", "no rule", "no rule", "read"])
        self.assertEqual([r["n"] for r in rows], [1, 2, 3, 4])

    def test_one_text_can_give_several_rules(self):
        row = read_one("Fever or high CRP leads to inflammation")
        self.assertEqual([r["rule"] for r in row["rules"]], ["fever -> inflammation", "CRP_high -> inflammation"])

    def test_duplicates_and_negation_limit(self):
        rows = list(read_texts(["a -> b", "a -> b", "~b -> c", "a -> a"]))
        self.assertEqual([r["rules"][0]["status"] for r in rows[:3]], ["new", "duplicate", "left out"])
        self.assertIn("Negation", rows[2]["rules"][0]["note"])
        self.assertEqual(rows[3]["status"], "no rule")

    def test_literature_and_prefix(self):
        s = "Loss of PTEN results in constitutive activation of AKT."
        self.assertEqual(read_one(s, "literature")["rules"][0]["rule"], "~PTEN -> AKT")
        self.assertEqual(read_one("evidence: " + s)["rules"][0]["rule"], "~PTEN -> AKT")
        self.assertEqual(read_one("The weather is nice.", "literature")["status"], "no rule")

    def test_passage_is_read_sentence_by_sentence(self):
        row = read_one("Fever causes cough.6,7 The sky is nice. Smoking causes fatigue.")
        self.assertEqual([r["rule"] for r in row["rules"]], ["fever -> cough", "smoking -> fatigue"])
        self.assertEqual([k["text"] for k in row["skipped"]], ["The sky is nice"])

    def test_no_rule_message_points_to_the_right_reader(self):
        self.assertIn("1 possible rule", read_one("EGFR activates KRAS.")["message"])
        self.assertIn("no gene acting on another either", read_one("The sky is nice.")["message"])

    def test_a_noun_alone_links_nothing(self):
        for s in ("HER2 expression and EGFR status were measured.", "We measured HER2 expression in EGFR mutant tumors.",
                  "Tumors are classified by HER2 expression: EGFR is also common."):
            self.assertEqual(read_one(s, "literature")["status"], "no rule", s)
        for s in ("HER2 drives EGFR expression.", "HER2 leads to increased EGFR expression.", "HER2-induced expression of EGFR"):
            self.assertEqual([r["rule"] for r in read_one(s, "literature")["rules"]], ["ERBB2 -> EGFR"], s)

    def test_hyphenated_symbols_and_insulin_receptor(self):
        def rules(s):
            return [r["rule"] for r in read_one(s, "literature")["rules"]]
        self.assertEqual(rules("IR activates AKT."), [])
        self.assertEqual(rules("IR, a form of radiation, activates AKT and IGF-1R."), [])
        self.assertEqual(rules("EGFR upregulates COX-2 expression."), ["EGFR -> PTGS2"])
        self.assertEqual(rules("ERK activates Elk-1."), ["ERK -> ELK1"])

    def test_round_2_names_signs_and_directions(self):
        for s, want in (("atm activates creb.", ["ATM -> CREB1"]),
                        ("Glycogen synthase kinase 3β activates c-jun.", ["GSK3B -> JUN"]),
                        ("Akt activates p27(Kip1).", ["AKT -> CDKN1B"]),
                        ("ERK activates SMAD2/3.", ["ERK -> SMAD2", "ERK -> SMAD3"]),
                        ("We studied the activation of Bad by AKT.", ["AKT -> BAD"]),
                        ("It has a bad effect on AKT activation.", []),
                        ("PTPN2 dephosphorylates STAT1.", ["~PTPN2 -> STAT1"]),
                        ("PTPN11 dephosphorylates and activates SRC.", ["PTPN11 -> SRC"]),
                        ("SMURF2 increased the poly-ubiquitination of YY1.", ["~SMURF2 -> YY1"]),
                        ("CDK4 induces RUNX2 phosphorylation, ubiquitylation and degradation.", ["~CDK4 -> RUNX2"]),
                        ("AURKA phosphorylates NDEL1. This phosphorylation reduces its stability.", ["~AURKA -> NDEL1"]),
                        ("AURKA phosphorylates NDEL1. This phosphorylation increases its stability.", ["AURKA -> NDEL1"]),
                        ("TCF3 drives CDKN1A expression.", ["TCF3 -> CDKN1A"]),
                        ("EGF increases KRT14 expression through activation of EGFR.", ["EGF -> KRT14", "EGF -> EGFR", "EGFR -> KRT14"]),
                        ("SNX9 induces cell growth, as shown by reversal with MEK inhibitors.", []),
                        ("TSC2 accelerates the conversion of RHEB from its active to its inactive state.", ["~TSC2 -> RHEB"])):
            got = [r["rule"] for r in read_one(s, "literature")["rules"]]
            self.assertEqual(sorted(got), sorted(want), s)

    def test_phosphorylation_alone_has_no_sign(self):
        for s in ("RAF1 phosphorylates RB1.", "RAF1-mediated phosphorylation of RB1 was seen.", "RB1 is phosphorylated by RAF1."):
            r = read_one(s, "literature")
            self.assertEqual((r["status"], r["rules"]), ("no rule", []), s)
            self.assertIn("does not say whether the phosphorylation activates or inhibits", r["message"], s)
        for s, want in (("RAF1 phosphorylates and thereby activates RB1.", "RAF1 -> RB1"),
                        ("RAF1 phosphorylates RB1, activating it.", "RAF1 -> RB1"),
                        ("RAF1 phosphorylates RB1 at S218 and thereby inhibits it.", "~RAF1 -> RB1"),
                        ("RB1 is inactivated and phosphorylated by RAF1.", "~RAF1 -> RB1"),
                        ("RAF1 phosphorylates RB1 at S218, promoting ligand-independent RB1 activity.", "RAF1 -> RB1")):
            self.assertEqual([r["rule"] for r in read_one(s, "literature")["rules"]], [want], s)

    def test_less_of_a_flips_the_sign(self):
        up, down = "AKT1 -> FOXO3", "~AKT1 -> FOXO3"
        for s, want in (("Decreased AKT1 levels lead to decreased expression of FOXO3.", up),
                        ("Decreased AKT1 levels lead to increased expression of FOXO3.", down),
                        ("Reduced expression of AKT1 increases FOXO3 activity.", down),
                        ("Lower AKT1 activity results in higher FOXO3 levels.", down),
                        ("Loss of AKT1 results in higher FOXO3 activity.", down),
                        ("Loss of AKT1 leads to decreased expression of FOXO3.", up),
                        ("Increased AKT1 levels lead to decreased expression of FOXO3.", down),
                        ("Increased AKT1 levels lead to higher expression of FOXO3.", up),
                        ("AKT1 reduced FOXO3 levels.", down)):
            self.assertEqual([r["rule"] for r in read_one(s, "literature")["rules"]], [want], s)

    def test_what_follows_sets_the_sign(self):
        up, down = ["AKT1 -> FOXO3"], ["~AKT1 -> FOXO3"]
        for s, want in (("FOXO3 is phosphorylated by AKT1, leading to its degradation.", down),
                        ("AKT1 phosphorylates FOXO3 and prevents its degradation.", up),
                        ("AKT1 phosphorylates FOXO3 at Ser253.", []),
                        ("AKT1 phosphorylates FOXO3 and blocks caspase activation.", []),
                        ("AKT1 binds FOXO3 and prevents its activation.", down),
                        ("AKT1 binds FOXO3.", []),
                        ("AKT1 interacts with FOXO3 but does not lead to its degradation.", []),
                        ("AKT1-mediated phosphorylation targets FOXO3 for proteasomal degradation.", down),
                        ("AKT1-dependent phosphorylation of FOXO3 enhances its stability.", up),
                        ("AKT1 regulates FOXO3 by promoting its degradation.", down),
                        ("AKT1 expression was measured in FOXO3-stimulated cells.", [])):
            self.assertEqual([r["rule"] for r in read_one(s, "literature")["rules"]], want, s)


class TestServer(unittest.TestCase):
    def setUp(self):
        self.server = Server(0)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close()

    def post(self, path, body, **headers):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode()

    def refused(self, *args, **kw):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.post(*args, **kw)
        e.exception.close()
        return e.exception.code

    def test_page_and_read(self):
        with urllib.request.urlopen(self.url) as r:
            self.assertIn(b"ELURS", r.read())
        rows = [json.loads(l) for l in self.post("/api/read", {"texts": ["a -> b", "?"]}).splitlines()]
        self.assertEqual([r["status"] for r in rows], ["read", "no rule"])

    def test_session_keeps_state_and_survives_errors(self):
        out = json.loads(self.post("/api/session", {"texts": ["load no_such_file", "rule: x -> y", "fact: x"]}))["answers"]
        self.assertIn("Could not do that", out[0])
        self.assertIn("Now concluded: y", out[2])
        self.assertIn("x -> y", json.loads(self.post("/api/session", {"texts": ["why y"]}))["answers"][0])

    def test_refuses_other_sites_and_bad_input(self):
        body = {"texts": ["show rules"]}
        self.assertEqual(self.refused("/api/session", body, Origin="http://evil.example"), 403)
        self.assertEqual(self.refused("/api/session", body, Host="evil.example"), 403)
        self.assertEqual(self.refused("/api/session", body, **{"Content-Type": "text/plain"}), 403)
        self.assertEqual(self.refused("/api/read", {"texts": "a -> b"}), 400)
        self.assertEqual(self.refused("/api/read", []), 400)


if __name__ == "__main__":
    unittest.main()
