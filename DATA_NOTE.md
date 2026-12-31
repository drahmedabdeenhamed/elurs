# Data behind this release

No training data is included in this release.

## The trained file

`genrule/models/rulegen_logic.json` is a small neural network (7,489 numbers) that can propose rules from data tables. Reading
sentences, judging and the chat do not use it. It was trained on practice tasks of three kinds:

| Share | Practice tasks |
| --- | --- |
| 33% | Made-up tasks with hidden rules |
| 33% | Made-up networks with the general shape of 15 KEGG pathway maps (counts only, no gene names) |
| 34% | Logic of 40 published Boolean models of non-human organisms, with the names removed |

The 40 models:

- 30 from the CANA package 1.0.0 (MIT License, Copyright (c) 2017 Rion Brattig Correia).
- 6 supplied by the authors: four versions of the Arabidopsis root stem cell niche (Azpeitia 2010), Drosophila mesoderm
  (Mbodj 2016) and the sea urchin embryo (Floc'hlay 2020).
- 4 more: fission yeast cell cycle (Davidich and Bornholdt 2008; Faure and Thieffry 2009), Drosophila segment polarity
  (Sanchez, Chaouiya and Thieffry 2008), C. elegans vulval precursor cells (Weinstein and Mendoza 2013) and
  E. coli iMC1010 (Covert et al. 2004).

The file holds only network numbers, with no model text and no gene names. No language model took part in the training.

## Gene names

The files in `genrule/lexicon/` were made from the HGNC complete set (https://www.genenames.org), downloaded 2026-12-20 and
released by HGNC under CC0.

## Example data

The sentences in `examples/made_up_sentences.csv` were written for this project. They are not evidence.
`examples/made_up_sources.jsonl` holds the readings and verdicts from one real run on them.
