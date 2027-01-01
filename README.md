# ELURS

**An AI-Driven Engine for Inferring Boolean Regulatory Rules from Text**

ELURS reads sentences about genes, writes them as IF-THEN rules, and answers questions from those rules. Every answer shows
the rule and the sentence behind it.

    "BRAF and MAP2K1 together activate ERK."   becomes   BRAF AND MAP2K1 -> ERK

![The ELURS chat: asked what happens to ERK if BRAF is lost, it answers that ERK turns off, and shows the rule and the sentence behind the answer](docs/elurs_chat.png)

ELURS is a research tool. It is not for medical decisions.

## Manuscript

**ELURS: An AI-Driven Engine for Inferring Boolean Regulatory Rules from Text**

*Manuscript under review.*

**Abstract.** Rule engines draw conclusions from explicit IF-THEN rules, and each conclusion can be traced to the rules
behind it. In Boolean models of gene regulation and disease, however, the rules are scattered across the literature and
laborious to extract by hand. ELURS converts sentences from the literature into interpretable IF-THEN rules that can be
reviewed by a human. Two independent readers, a deterministic look-up and a language model (Qwen3 8B), find rules in each
sentence. A separate Claude judge then checks whether the sentence supports each rule. The engine reasons with the accepted
rules by forward chaining, and it shows the rule, the sentence and the verdict behind each answer, so that a person can
assess the evidence. We present the complete workflow, from reading a sentence to a proof that a person can verify. The rule
learner was trained on the logic of 40 non-human Boolean models and KEGG pathway structures; training, comparisons and
ablations are reported in a follow-up study. We evaluated the two readers on 250 sentences from published papers, with 330
claims curated in SIGNOR: the look-up found 21% of the claims and Qwen3 8B found 39%. The judge rejected 98% of deliberately
altered rules but accepted only 77% of curated claims, below the pre-specified threshold of 80%. The engine captures the
provenance of each rule and its answer, and traces them back to the original sentence. ELURS is available via a web interface
and also executable on a terminal to run on the user's own computer. The code is available at
https://github.com/drahmedabdeenhamed/elurs.

**Keywords:** rule extraction, Boolean models, literature mining, language models, forward chaining, provenance,
interpretable AI.

## Quick start

You need Python 3.10 or newer. Nothing else is required for the word-based rules, the engine and the web page.

1. Download this repository and open a terminal in its folder.
2. Run:

       python3 -m genrule.web --record examples/made_up_sources.jsonl

3. Your browser opens the page. If it does not, go to http://127.0.0.1:8765. Press Ctrl+C in the terminal to stop.

On Windows, write `py` in place of `python3`. ELURS was developed on macOS.

| Tab | What it does | Needs |
| --- | --- | --- |
| One rule | Reads one sentence and shows its rules | Python only |
| Bulk | Reads a list or a file and exports the rules | Python only |
| Chat | Answers questions from the accepted rules, with proof | A model in Ollama, or Claude (below) |

The example record holds three made-up sentences that were already read and judged. In the Chat tab, choose a model and ask:
"What happens to ERK if BRAF is lost?"

## Use ELURS in another project

You can install ELURS straight from GitHub, with no download by hand. The package is called `genrule`. In the Python
environment of your other project, run:

    python3 -m pip install "git+https://github.com/drahmedabdeenhamed/elurs.git@v0.3.0"

`@v0.3.0` keeps your project on that version. Leave it out to get the newest code. To list ELURS in a `requirements.txt`:

    genrule @ git+https://github.com/drahmedabdeenhamed/elurs.git@v0.3.0

Then, in Python:

    from genrule.bulk import read_one

    result = read_one("BRAF and MAP2K1 together activate ERK.", mode="literature")
    for r in result["rules"]:
        print(r["rule"])          # BRAF & MAP2K1 -> ERK

The command `elurs` opens the web page.

To change the ELURS code while you use it, install an editable copy:

    git clone https://github.com/drahmedabdeenhamed/elurs.git
    python3 -m pip install -e ./elurs

## Add the language models (optional)

See what is ready on your computer, and what to do about the rest:

    python3 -m genrule.pipeline --check

Each step has its own model:

| Step | Model | Can you change it? |
| --- | --- | --- |
| Reading | Qwen3 8B in Ollama, beside the word-based rules | You can leave it out |
| Judging | Claude | Not yet |
| Chat | Claude, or any open-weight chat model in Ollama | Yes, in the web page |

### Choose a model for the chat

The Chat tab has a **Model** menu. It lists Claude and the chat models that Ollama has on your computer. One is enough.
To add an open-weight model, install Ollama from https://ollama.com/download, open it, and get one of these, or any other
chat model from https://ollama.com/library:

| Model | Command |
| --- | --- |
| Llama 3.1 8B | `ollama pull llama3.1:8b` |
| Gemma 2 9B | `ollama pull gemma2:9b` |
| Qwen3 8B (also the second reader) | `ollama pull qwen3:8b` |
| Qwen2.5 7B | `ollama pull qwen2.5:7b` |

Each is a download of about 5 GB. Click the Chat tab again, and the new model is in the menu.

- With an Ollama model, nothing leaves your computer.
- The engine works out the answer and its proof, whichever model you choose. The model only turns your question into a command
  and words the result.
- A small model may misread a question. Ask a full question, and check the "Change" line in the proof. If the model misses a
  change named in usual words, such as "BRAF is lost", the page shows a warning in place of an answer, with a plainer question
  to click.
- Embedding models and Ollama's cloud models are not listed.

### Qwen3 8B, the second reader

Qwen runs on your own computer, through the free program Ollama. Your sentences do not leave the computer for this step.

1. Install Ollama from https://ollama.com/download and open it. On Linux, start it with `ollama serve`.
2. Get the model once. This is a download of several gigabytes:

       ollama pull qwen3:8b

3. Run the check again. It should say that Qwen3 8B is ready.

ELURS finds Ollama by itself at http://localhost:11434. If yours runs elsewhere, add `--ollama http://ADDRESS:PORT`.
The web page takes `--ollama` too. To read without Qwen, add `--without-qwen`: the word-based rules then read alone.

### Claude, the judge

1. Install Claude Code: https://code.claude.com/docs/en/setup
2. Sign in with a Claude plan: `claude auth login`

ELURS uses this sign-in and never an API key. The judge sends each sentence, its rule and the names of its genes to Claude.
If you choose Claude for the chat, your question, the gene names and the engine's result go to Claude too.

## Use your own sentences

Make a .csv file with a column `sentence` and, if you know it, a column `paper` (such as a PubMed ID).

    python3 -m genrule.pipeline my_sentences.csv
    python3 -m genrule.web

The first command reads each sentence, writes the rules and asks the judge. It saves everything in `log/sources.jsonl`, so
a stopped run goes on where it was. The second command opens the page with your accepted rules.

To try the whole path on the three made-up sentences:

    python3 -m genrule.pipeline examples/made_up_sentences.csv --record log/try.jsonl

## How it works

1. **Reading.** Word-based rules and Qwen3 8B find claims in a sentence, such as "MDM2 inhibits TP53".
2. **Engine.** Each claim becomes a rule. "A and B together" becomes one rule that needs both.
3. **Judge.** Claude compares each rule with its sentence and accepts it, rejects it or is unsure.
4. **Web interface.** The engine answers questions from the accepted rules. The model you choose only turns the question into a
   command and words the result. The proof comes from the engine and the saved record.

The engine works in rounds. It starts with the genes that are on, turns on the gene of every rule whose conditions hold, and
repeats until nothing new turns on. This is called forward chaining. For "what if", it runs again with the change and compares.

![Animation on a made-up example: rules turn on ERK and TP53, then MYC. When BRAF is lost, ERK and MYC stay off and TP53 stays on](docs/elurs_engine.gif)

ELURS can also learn AND/OR/NOT rules from tables of ON/OFF data (`genrule/tablelearn.py`, `genrule/nestedlearn.py`).

## Known limits

- The language models can miss claims or read them wrongly, and the judge can be wrong. Check rules that matter.
- "B is regulated by A" may be read in the wrong direction.
- The chat cannot use NOT on a gene that another rule turns on. It lists such rules as left out.
- There are no buttons yet to accept or reject a rule by hand.

## Tests

    python3 -m unittest discover -s tests

No language model is called. Some tests need numpy (`pip install numpy`).

## License and data

The code is under the MIT License (`LICENSE`). Gene names come from HGNC (`NOTICE`). `DATA_NOTE.md` says what the small
rule generator in `genrule/models/` was trained on.
