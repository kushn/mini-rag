# Data — Mini-RAG

## Corpus (`corpus.txt`)

Test corpus is Paul Graham's essay *"What I Worked On"*, pulled from a
public GitHub mirror. It was chosen for two practical reasons:

- It's long enough to produce a meaningful number of overlapping chunks
  (180-word windows with 45-word overlap).
- It contains a set of distinctive, checkable factual anchors (specific
  named things the essay discusses) that make it possible to build an
  honest gold-set evaluation instead of a hand-guessed one.

**Note on use:** the essay itself is copyrighted by its author. It's used
here only as a private local test fixture for retrieval evaluation — it
is not redistributed, republished, or shown to end users. If you plan to
publish this repo publicly, either keep `corpus.txt` out of version control
(add it to `.gitignore`, document how to fetch it) or swap in a public-
domain corpus (e.g. a Project Gutenberg text) so the repo is self-contained
without redistributing someone else's writing.

## Gold set (used by `evaluate.py`)

12 question/answer pairs, built as follows:

1. Grep the corpus for a set of distinctive named anchors (specific systems,
   companies, and terms mentioned in the essay).
2. Verify each anchor phrase actually appears verbatim in the corpus —
   don't write a question until its answer is confirmed present.
3. Write a natural-language question whose expected answer is that
   verified substring.

This ordering matters: writing questions *after* verifying the anchors
means a low recall score reflects a real retrieval miss, not a bad gold
label.

## If you swap in your own corpus

`evaluate.py`'s gold set is corpus-specific — it will need new
question/answer pairs verified against whatever text you use. The chunking,
BM25, TF-IDF, and RRF code in `rag_core.py` is corpus-agnostic and needs no
changes.
