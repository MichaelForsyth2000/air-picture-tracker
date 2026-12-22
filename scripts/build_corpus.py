"""Build the assistant's document library: AIM + project notes + results -> data/rag/corpus.jsonl."""
from collections import Counter

from air_picture.rag import CORPUS_FILE, build_corpus, save_corpus

passages = build_corpus()
save_corpus(passages)
counts = Counter(p.source for p in passages)
words = sum(len(p.text.split()) for p in passages)
print(f"{len(passages)} passages ({dict(counts)}), {words:,} words -> {CORPUS_FILE}")
if counts["aim"] == 0:
    print("No AIM passages: run scripts/download_aim.py first")
for source in ("aim", "doc", "result"):
    example = next((p for p in passages if p.source == source), None)
    if example:
        print(f"\n[{example.id}] {example.title}\n  {example.text[:200]}...")