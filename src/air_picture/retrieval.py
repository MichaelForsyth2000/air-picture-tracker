"""Three ways to find the right passages, and a fair way to compare them (step 14b).

- BM25 (step 14a): matches the words in the question. Precise for names,
  numbers and jargon ("ADS-B", "GOSPA", "4-3-3"), but misses a passage that
  says the same thing in different words.
- Embeddings: a small neural network (BAAI/bge-small-en-v1.5, 33M
  parameters, run locally with ONNX through fastembed, no API) turns each
  passage and question into a 384-number vector so that texts with similar
  MEANING end up close together. Finds paraphrases, but can blur exact
  terms and numbers.
- Hybrid: reciprocal rank fusion (Cormack et al., 2009). Each method ranks
  the passages; a passage scores 1/(60 + rank) from each list, summed.
  No score scaling to tune, and a passage that both methods like wins.

On top of any of them, a diversity cap keeps at most 2 passages from the
same source (one results table, one AIM paragraph, one note section), so
near-duplicate rows of a big table can't fill the whole top 5.
"""
import hashlib
import re
from pathlib import Path

import numpy as np

from air_picture.rag import BM25, CORPUS_FILE

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RRF_K = 60
MAX_PER_SOURCE = 2
CANDIDATES = 50          # how deep each method's list goes before fusing


def source_of(passage_id):
    """Which table, AIM paragraph or note section a passage comes from.

    'result:flags_sweep#12' -> 'result:flags_sweep', 'aim:4-3-3#2' -> 'aim:4-3-3',
    'doc:system#edge-node-2' -> 'doc:system#edge-node' (the #part is the section there).
    """
    if passage_id.startswith("doc:"):
        return re.sub(r"-\d+$", "", passage_id)
    return passage_id.split("#")[0]


def diversify(ranked, k, max_per_source=MAX_PER_SOURCE):
    out, seen = [], {}
    for p, s in ranked:
        src = source_of(p.id)
        if seen.get(src, 0) < max_per_source:
            out.append((p, s))
            seen[src] = seen.get(src, 0) + 1
        if len(out) == k:
            break
    return out


class FastEmbedder:
    """Local embedding model. Downloads about 70 MB the first time, then works offline."""

    def __init__(self, model_name=EMBED_MODEL):
        from fastembed import TextEmbedding
        self.name = model_name
        self.model = TextEmbedding(model_name)

    def passages(self, texts):
        return np.array(list(self.model.passage_embed(texts)))

    def query(self, text):
        return np.array(list(self.model.query_embed([text])))[0]


class EmbeddingIndex:
    def __init__(self, passages, embedder=None, cache_dir=Path(CORPUS_FILE).parent):
        self.passages = passages
        self.embedder = embedder or FastEmbedder()
        texts = [p.title + ". " + p.text for p in passages]
        key = hashlib.sha1(("\n".join(texts) + self.embedder.name).encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"embeddings_{key}.npy"
        if cache.exists():
            vectors = np.load(cache)
        else:
            vectors = self.embedder.passages(texts)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query, k=5):
        q = self.embedder.query(query)
        sims = self.vectors @ (q / np.linalg.norm(q))
        best = np.argsort(-sims)[:k]
        return [(self.passages[i], float(sims[i])) for i in best]


class Retriever:
    """search_docs for the assistant: method 'bm25', 'embed' or 'hybrid', optional diversity cap."""

    def __init__(self, passages, method="hybrid", diverse=True, embedder=None):
        self.method, self.diverse = method, diverse
        self.bm25 = BM25(passages)
        self.embed = EmbeddingIndex(passages, embedder) if method in ("embed", "hybrid") else None

    def ranked(self, query, depth=CANDIDATES):
        if self.method == "bm25":
            return self.bm25.search(query, depth)
        if self.method == "embed":
            return self.embed.search(query, depth)
        fused = {}
        for results in (self.bm25.search(query, depth), self.embed.search(query, depth)):
            for rank, (p, _) in enumerate(results, 1):
                entry = fused.setdefault(p.id, [p, 0.0])
                entry[1] += 1.0 / (RRF_K + rank)
        return sorted(((p, s) for p, s in fused.values()), key=lambda x: -x[1])

    def search(self, query, k=5):
        ranked = self.ranked(query)
        return diversify(ranked, k) if self.diverse else ranked[:k]
    