# Mini-RAG: A Retrieval Engine Built From Scratch

Most "RAG project" resume entries are the same 20 lines of LangChain glued to
a vector database. This one skips the framework and implements the retrieval
core directly, so the interesting parts — tokenization, BM25 scoring, rank
fusion — are visible and testable rather than hidden behind an API call.

## What's here

| File | Purpose |
|---|---|
| `rag_core.py` | Chunking, from-scratch Okapi BM25, TF-IDF (sklearn), Reciprocal Rank Fusion |
| `evaluate.py` | 12-question gold-set evaluation harness (Recall@k, MRR, latency) |
| `ask.py` | Generation layer — retrieves top-k chunks, calls the Claude API to answer strictly from them |
| `data/corpus.txt` | Test corpus (see `data/README.md` for source) |
| `data/README.md` | Data provenance and gold-set methodology |

## How it works

1. **Chunk** the corpus into overlapping windows (180 words, 45-word overlap)
   so no answer gets split across a chunk boundary.
2. **Retrieve** with three interchangeable rankers:
   - **BM25**, implemented from scratch (term frequency saturation + inverse
     document frequency, the same formula behind Elasticsearch/Lucene).
   - **TF-IDF cosine similarity**, via `sklearn.TfidfVectorizer`.
   - **Hybrid**, combining both rankings with Reciprocal Rank Fusion (RRF).
3. **Generate** — `ask.py` takes the top-k chunks, builds a grounded prompt
   ("answer only from this context"), and calls Claude to produce the final
   answer.

## Running it

```bash
pip install -r requirements.txt

# Evaluate retrieval only (no API key needed)
python3 evaluate.py

# Ask a question end-to-end (needs an API key)
export ANTHROPIC_API_KEY=sk-ant-...
python3 ask.py "What was the first computer Paul Graham programmed on?"
```

## Results

Evaluated on a 12-question gold set built from verified anchor phrases in the
corpus (102 chunks from a 13,814-word essay, 180-word windows / 45-word
overlap):

| Method | Recall@5 | MRR@5 | Latency (median) |
|---|---|---|---|
| **BM25 (from scratch)** | **11/12** | **0.711** | 0.45 ms |
| TF-IDF cosine | 10/12 | 0.674 | 0.56 ms |
| Hybrid (RRF) | 10/12 | 0.694 | 1.04 ms |

**Key finding:** BM25 alone beats both TF-IDF and the RRF hybrid on this
corpus — on every metric. That's a legitimate, defensible result rather than
a bug. RRF only helps when two rankers make *different* mistakes that fusion
can average out; here BM25 is simply the stronger ranker on its own (its
term-frequency saturation and length normalization suit this corpus's mix of
chunk lengths better than raw TF-IDF cosine), so blending in the weaker
ranker's votes pulls the fused ranking slightly *toward* TF-IDF's worse
answers rather than improving on BM25's. Fusion helps when combining peers
of similar strength that disagree in complementary ways — not when one
ranker is already dominant. Also worth noting: hybrid costs roughly 2x BM25's
latency for a worse result here — a useful thing to say in an interview,
since more machinery isn't free and should earn its keep empirically, not by
assumption.

## Design choices worth defending in an interview

- **BM25 from scratch, not a library call.** The point of the project is to
  show you understand *why* BM25 outperforms raw TF-IDF (term-frequency
  saturation via the `k1` parameter, and document-length normalization via
  `b`) — not just that you can import it.
- **Gold set built from verified anchor phrases**, not hand-guessed
  questions — every expected answer substring is checked against the corpus
  before being used, so the evaluation numbers are trustworthy rather than
  circular.
- **Retrieval and generation are decoupled.** `evaluate.py` runs fully
  offline; only `ask.py`'s final answer step needs an API key. This makes
  the retrieval quality claims independently verifiable.

## Limitations / next steps

- Single-corpus evaluation (12 questions) — a larger, more adversarial gold
  set (paraphrases, multi-hop questions) would stress-test hybrid retrieval
  more fairly.
- No dense/embedding retriever baseline — adding one (e.g. a small sentence
  embedding model) would make the "when does hybrid actually help"
  discussion sharper.
- No answer-level evaluation (faithfulness/groundedness of the generated
  answer) — only retrieval is currently measured.
