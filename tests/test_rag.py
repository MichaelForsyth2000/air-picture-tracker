"""Building the library and searching it (steps 14a-14b). No downloads: tiny HTML,
markdown and CSV files are written to a temp folder, and a hashing embedder
stands in for the real embedding model."""
import pytest

from air_picture import retrieval
from air_picture.rag import BM25, Passage, aim_passages, doc_passages, result_passages, split_words, tokenize
from air_picture.retrieval import Retriever, diversify, source_of

AIM_HTML = """<html><nav>menu</nav><body>
<h3>4-3-3. Traffic Patterns</h3><p>Unless otherwise indicated, all turns in the traffic pattern are to the left.</p>
<p>Enter the pattern at 1,000 feet above airport elevation.</p>
<h3>4-3-4. Visual Indicators at Airports Without an Operating Control Tower</h3>
<p>A segmented circle shows the traffic pattern direction.</p>
<h3>4-4-1. Wrong section</h3><p>Not part of 4-3.</p></body></html>"""


def test_split_words_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(500)]
    chunks = split_words(" ".join(words), max_words=220, overlap=40)
    assert all(len(c.split()) <= 220 for c in chunks)
    assert chunks[1].split()[0] == "w180"                       # 40-word overlap
    assert set(" ".join(chunks).split()) == set(words)
    assert split_words("") == [] and split_words("a b") == ["a b"]


def test_aim_page_is_split_by_paragraph_number():
    ps = aim_passages("4-3", AIM_HTML)
    assert [p.id for p in ps] == ["aim:4-3-3#1", "aim:4-3-4#1"]
    assert "left" in ps[0].text and "menu" not in ps[0].text
    assert ps[0].url.endswith("chap4_section_3.html#4-3-3")


def test_doc_and_result_passages(tmp_path):
    note = tmp_path / "system.md"
    note.write_text("# System\n\n## Edge node\nRuns in 4.5 ms per scan.\n\n## Known limits\nOne airfield only.\n")
    ps = doc_passages(note)
    assert [p.id for p in ps] == ["doc:system#edge-node", "doc:system#known-limits"]
    table = tmp_path / "stress.csv"
    table.write_text("pd,gospa\n" + "\n".join(f"{0.5 + i / 40},{400 - i}" for i in range(10)))
    rs = result_passages(table)
    assert [p.id for p in rs] == ["result:stress#1", "result:stress#2"]   # 8 rows per passage
    assert "pd = 0.5; gospa = 400." in rs[0].text


def test_tokenize_keeps_codes_and_numbers():
    assert tokenize("What is AIM 4-3-3 and 0.99 GOSPA?") == ["aim", "4-3-3", "0.99", "gospa"]


@pytest.fixture
def library():
    return [
        Passage("aim:4-3-3#1", "aim", "Traffic patterns", "All turns in the traffic pattern are to the left."),
        Passage("aim:4-3-3#2", "aim", "Traffic patterns", "Enter the pattern at pattern altitude, 1,000 feet."),
        Passage("aim:4-3-3#3", "aim", "Traffic patterns", "More about the traffic pattern and pattern legs."),
        Passage("aim:4-5-7#1", "aim", "ADS-B", "ADS-B broadcasts a GNSS position from the aircraft."),
        Passage("doc:system#edge-node", "doc", "Edge node", "The edge node processes a scan in 4.5 ms."),
        Passage("doc:system#edge-node-2", "doc", "Edge node", "Sending tracks instead of plots halves bandwidth."),
        Passage("result:stress#1", "result", "Stress test", "pd = 0.5; gospa = 454."),
    ]


def test_bm25_ranks_the_matching_passage_first(library):
    bm = BM25(library)
    assert bm.search("ADS-B position")[0][0].id == "aim:4-5-7#1"
    assert bm.search("edge node scan time")[0][0].id == "doc:system#edge-node"
    assert bm.search("zzz unknown words") == []


def test_source_of_groups_chunks_of_the_same_section():
    assert source_of("aim:4-3-3#2") == "aim:4-3-3"
    assert source_of("result:flags_sweep#12") == "result:flags_sweep"
    assert source_of("doc:system#edge-node-2") == "doc:system#edge-node"
    assert source_of("doc:system#two-radar-fusion") == "doc:system#two-radar-fusion"


def test_diversity_cap(library):
    ranked = [(p, 1.0) for p in library]
    top = diversify(ranked, k=4)
    assert [p.id for p, _ in top] == ["aim:4-3-3#1", "aim:4-3-3#2", "aim:4-5-7#1", "doc:system#edge-node"]


@pytest.mark.parametrize("method", ["bm25", "embed", "hybrid"])
def test_retriever_methods(library, embedder, tmp_path, monkeypatch, method):
    # keep the embedding cache out of the repo's data/ folder
    monkeypatch.setattr(retrieval.EmbeddingIndex.__init__, "__defaults__", (None, tmp_path))
    r = Retriever(library, method, diverse=True, embedder=embedder)
    hits = r.search("which way do you turn in the traffic pattern left", k=3)
    assert hits[0][0].id.startswith("aim:4-3-3")
    assert sum(source_of(p.id) == "aim:4-3-3" for p, _ in hits) <= 2
