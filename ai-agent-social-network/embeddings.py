"""Sparse semantic vectors plus an inverted index.

Stand-in for 'dense embedding + HNSW' in the design: same interface (embed, index.query top-K
by cosine), no external service. Words are stemmed, and each taxonomy topic found in the text
becomes an extra weighted term, so 'UPI' and 'wallet' both light up the same 'payments' term.
To use a real embedding model, replace embed() and SparseIndex with a dense model and pgvector."""
import math, re
from collections import defaultdict
from taxonomy import extract_topics, stem

STOP = frozenset("""the and for with from that this you your our are was were has have had not
but all any can will new now more its into out per via also than then very just over under they
them their there here who what when where which while about after before between""".split())
TOPIC_WEIGHT = 2.0

def normalize(vec):
    n = math.sqrt(sum(v * v for v in vec.values()))
    return {k: v / n for k, v in vec.items()} if n else {}

def embed(text, boost=()):
    """Text -> unit-length sparse vector. `boost` adds declared topics."""
    vec = defaultdict(float)
    for tok in re.findall(r"[a-z]+", (text or "").lower()):
        s = stem(tok)
        if len(s) >= 3 and s not in STOP:
            vec[s] += 1.0
    for t in set(extract_topics(text)) | set(boost):
        vec["topic:" + t] += TOPIC_WEIGHT
    return normalize(vec)

def cosine(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())

class SparseIndex:
    """term -> {id: weight}. A query only touches agents sharing a term with the post."""
    def __init__(self):
        self.vecs, self.postings = {}, defaultdict(dict)

    def add(self, id_, vec):
        self.remove(id_)
        self.vecs[id_] = vec
        for term, w in vec.items():
            self.postings[term][id_] = w

    def remove(self, id_):
        for term in self.vecs.pop(id_, {}):
            self.postings[term].pop(id_, None)

    def query(self, vec, k=50):
        scores = defaultdict(float)
        for term, w in vec.items():
            for id_, x in self.postings.get(term, {}).items():
                scores[id_] += w * x
        return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
