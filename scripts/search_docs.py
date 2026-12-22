"""Try the search: python3 scripts/search_docs.py "how wide is a traffic pattern" """
import sys

from air_picture.rag import BM25, load_corpus

query = " ".join(sys.argv[1:]) or "what does ADS-B transmit"
index = BM25(load_corpus())
print(f"query: {query}\n")
for rank, (p, score) in enumerate(index.search(query, k=5), 1):
    print(f"{rank}. [{p.id}] score {score:.2f}  {p.title}")
    print(f"   {p.text[:180]}...\n")