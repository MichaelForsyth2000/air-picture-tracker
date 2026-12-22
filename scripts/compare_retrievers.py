"""Step 14b: which search finds the right passage? BM25 vs embeddings vs hybrid, with and without the diversity cap.

16 questions, each with the source(s) that answer it. Many are worded
differently from the passage on purpose (that is how people ask). A hit is
any passage from a correct source in the top 5. MRR = mean of 1/rank of
the first correct passage (1.0 = always first). Writes
results/retrieval_compare.csv. Step 15 does the full evaluation (~40
questions, plus the answers themselves).
"""
import pandas as pd

from air_picture.data import REPO_ROOT
from air_picture.rag import load_corpus
from air_picture.retrieval import Retriever, source_of

QUESTIONS = [
    ("which direction should pilots turn when flying around the airfield circuit", ["aim:4-3-3"]),
    ("how is the airport traffic pattern entered", ["aim:4-3-3"]),
    ("what should a pilot do if they must make an unexpected turn near the runway", ["aim:4-3-5"]),
    ("what information does an aircraft broadcast about its own position", ["aim:4-5-7"]),
    ("when must the transponder be switched on", ["aim:4-1-20"]),
    ("how often does the system raise a false alarm on normal traffic", ["doc:system#advisory-flags", "result:flags_sweep", "result:flags"]),
    ("is the radar real", ["doc:system#simulated-radar"]),
    ("can this system be used to pick targets", ["doc:system#scope-and-intended-use"]),
    ("how does the edge node cope if the link to the cloud drops", ["doc:system#edge-node"]),
    ("how accurate is the tracker compared with Dstl's software", ["doc:system#tracker", "result:benchmark"]),
    ("what happens when the radar misses half its detections", ["doc:system#stress-test", "result:stress"]),
    ("how sure is the prediction of where an aircraft will be in 30 seconds", ["doc:system#prediction-cones", "result:conformal"]),
    ("does combining two radars help", ["doc:system#two-radar-fusion", "result:fusion"]),
    ("how long does the cloud take to answer a scan", ["doc:system#cloud-deployment"]),
    ("what are the weaknesses of this system", ["doc:system#known-limits"]),
    ("how much better is the machine learning model than the Kalman filter at predicting", ["doc:system#learned-motion-model", "result:motion_model"]),
]


def evaluate(retriever, k=5):
    hits, rr, misses = 0, 0.0, []
    for question, gold in QUESTIONS:
        results = retriever.search(question, k)
        ranks = [i for i, (p, _) in enumerate(results, 1) if source_of(p.id) in gold]
        hits += bool(ranks)
        rr += 1 / ranks[0] if ranks else 0.0
        if not ranks:
            misses.append(question)
    n = len(QUESTIONS)
    return {"hit_at_5": hits / n, "mrr": rr / n}, misses


def main(embedder=None):
    passages = load_corpus()
    sources = {source_of(p.id) for p in passages}
    for _, gold in QUESTIONS:
        for g in gold:
            if g not in sources:
                print(f"warning: {g} is not in the library")
    rows = []
    for method in ("bm25", "embed", "hybrid"):
        for diverse in (False, True):
            r = Retriever(passages, method, diverse, embedder=embedder)
            scores, misses = evaluate(r)
            rows.append({"method": method, "diversity_cap": diverse, **scores, "missed": len(misses)})
            if method == "hybrid" and diverse:
                print("hybrid + cap misses:", misses or "none")
    table = pd.DataFrame(rows)
    table.to_csv(REPO_ROOT / "results" / "retrieval_compare.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    