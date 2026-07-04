import statistics
import time

from rag_core import BM25, TfidfRetriever, chunk, rrf

GOLD = [
    ("What was the first computer Paul Graham programmed on?",        "IBM 1401"),
    ("Which microcomputer did he eventually get at home?",            "TRS-80"),
    ("Which AI program from a novel-like demo inspired him?",         "SHRDLU"),
    ("What book about Lisp did he write?",                            "On Lisp"),
    ("At which document software company did he work?",               "Interleaf"),
    ("What was the startup that let users build online stores?",      "Viaweb"),
    ("What investment firm did he cofound later?",                    "Y Combinator"),
    ("Where did he study painting in the United States?",             "RISD"),
    ("Which academy in Florence did he attend?",                      "Accademia"),
    ("What news aggregator site did he build?",                       "Hacker News"),
    ("Who suggested he start his own investment firm?",               "Jessica"),
    ("What kind of courses did he take alongside AI in college?",     "philosophy courses"),
]


def evaluate(name, rank_fn, gold, k=5):
    hits, rr, times = 0, [], []
    for question, anchor in gold:
        t0 = time.perf_counter()
        top = rank_fn(question, k)
        times.append((time.perf_counter() - t0) * 1000)
        rank = next((r for r, c in enumerate(top, 1)
                     if anchor.lower() in CHUNKS[c].lower()), None)
        if rank is not None:
            hits += 1
            rr.append(1.0 / rank)
        else:
            rr.append(0.0)
    print(f"{name:<18} Recall@{k} = {hits}/{len(gold)}"
          f"   MRR@{k} = {sum(rr)/len(rr):.3f}"
          f"   median latency = {statistics.median(times):.2f} ms")


if __name__ == "__main__":
    text = open("data/corpus.txt").read()
    CHUNKS = chunk(text, size=180, overlap=45)
    print(f"corpus: {len(text.split())} words -> {len(CHUNKS)} chunks "
          f"(180-word windows, 45-word overlap)")

    for _, anchor in GOLD:
        assert anchor.lower() in text.lower(), f"gold anchor missing: {anchor}"
    print(f"gold set: {len(GOLD)} questions, all anchors verified in corpus\n")

    bm25 = BM25(CHUNKS)
    tfidf = TfidfRetriever(CHUNKS)

    evaluate("BM25 (scratch)", lambda q, k: bm25.rank(q, k), GOLD)
    evaluate("TF-IDF cosine",  lambda q, k: tfidf.rank(q, k), GOLD)
    evaluate("Hybrid (RRF)",
             lambda q, k: rrf([bm25.rank(q, 10), tfidf.rank(q, 10)], k), GOLD)
