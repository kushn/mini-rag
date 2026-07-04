"""
Mini-RAG retrieval core, implemented from primitives.
"""
import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def chunk(text, size=180, overlap=45):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, max(len(words) - overlap, 1), step):
        piece = " ".join(words[start:start + size])
        if piece:
            chunks.append(piece)
    return chunks


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / len(self.doc_len)
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for t in self.doc_tokens:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1.0)
                    for w, d in df.items()}

    def score(self, query, i):
        s = 0.0
        dl = self.doc_len[i]
        for w in tokenize(query):
            if w not in self.idf:
                continue
            f = self.tf[i][w]
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += self.idf[w] * f * (self.k1 + 1) / denom
        return s

    def rank(self, query, k=5):
        scores = [(self.score(query, i), i) for i in range(len(self.tf))]
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


class TfidfRetriever:
    def __init__(self, docs):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform(docs)

    def rank(self, query, k=5):
        from sklearn.metrics.pairwise import linear_kernel
        q = self.vec.transform([query])
        sims = linear_kernel(q, self.mat).ravel()
        return sims.argsort()[::-1][:k].tolist()


def rrf(rankings, k=5, c=60):
    scores = Counter()
    for ranking in rankings:
        for r, doc in enumerate(ranking):
            scores[doc] += 1.0 / (c + r + 1)
    return [d for d, _ in scores.most_common(k)]
