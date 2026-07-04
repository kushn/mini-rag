"""
RAG answer layer: retrieve top-k chunks with BM25, then ask Claude to answer
strictly from them.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 ask.py "What was the first computer Paul Graham programmed on?"

Retrieval runs (and is evaluated) fully offline; only this generation step
needs the API key.
"""
import json
import os
import sys
import urllib.request

from rag_core import BM25, chunk

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-6"


def retrieve(question, k=4):
    text = open(os.path.join(os.path.dirname(__file__), "data", "corpus.txt")).read()
    chunks = chunk(text, size=180, overlap=45)
    bm25 = BM25(chunks)
    return [chunks[i] for i in bm25.rank(question, k)]


def answer(question, contexts):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        sys.exit("Set ANTHROPIC_API_KEY to run generation. "
                 "Retrieval and evaluation (evaluate.py) work without it.")
    context_block = "\n\n---\n\n".join(contexts)
    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say so explicitly "
        "instead of guessing.\n\n"
        f"<context>\n{context_block}\n</context>\n\n"
        f"Question: {question}"
    )
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({
            "model": MODEL,
            "max_tokens": 400,
            "messages": [{"role": "user", "content": prompt}],
        }).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
    )
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    return "".join(b["text"] for b in data["content"] if b["type"] == "text")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What was the first computer Paul Graham programmed on?"
    ctx = retrieve(q)
    print(f"[retrieved {len(ctx)} chunks]\n")
    print(answer(q, ctx))
