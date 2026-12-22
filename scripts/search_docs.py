"""Try the search: python3 scripts/search_docs.py "how wide is a traffic pattern" [--method bm25|embed|hybrid]"""
import argparse

from air_picture.rag import load_corpus
from air_picture.retrieval import Retriever

parser = argparse.ArgumentParser()
parser.add_argument("query", nargs="*", default=["what does ADS-B transmit"])
parser.add_argument("--method", default="hybrid", choices=["bm25", "embed", "hybrid"])
parser.add_argument("--no-cap", action="store_true", help="turn off the 2-per-source diversity cap")
args = parser.parse_args()

query = " ".join(args.query)
retriever = Retriever(load_corpus(), args.method, diverse=not args.no_cap)
print(f"query: {query}  ({args.method}{'' if args.no_cap else ', max 2 per source'})\n")
for rank, (p, score) in enumerate(retriever.search(query, k=5), 1):
    print(f"{rank}. [{p.id}] score {score:.3f}  {p.title}")
    print(f"   {p.text[:180]}...\n")