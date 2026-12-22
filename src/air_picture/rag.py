"""Document library and search for the analyst assistant (step 14).

The assistant must answer from evidence, so first we need a library of
passages it can search and cite. Three kinds of source:

1. FAA Aeronautical Information Manual (AIM), chapter 4 (air traffic
   control: services, airport operations and traffic patterns,
   clearances and separation, surveillance systems). A US government
   work, so public domain. Downloaded by scripts/download_aim.py, never
   committed.
2. This project's own notes, docs/knowledge/*.md: what the system is,
   how it was built, its limits.
3. This project's results, results/*.csv, turned into short text
   passages so that every number the assistant quotes can be traced to
   a file.

Each passage gets a stable id (e.g. "aim:4-3-3#2", "doc:system#limits",
"result:stress#1") that the assistant must cite.

Search here is BM25, the classic keyword ranking used by search engines,
written out in full (about 30 lines) so it's clear what it does. Step 14b
adds embedding search and a hybrid of the two.
"""
import html
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from air_picture.data import REPO_ROOT

AIM_DIR = REPO_ROOT / "data" / "raw" / "aim"
KNOWLEDGE_DIR = REPO_ROOT / "docs" / "knowledge"
RESULTS_DIR = REPO_ROOT / "results"
CORPUS_FILE = REPO_ROOT / "data" / "rag" / "corpus.jsonl"

AIM_SECTIONS = {
    "4-1": "Services Available to Pilots",
    "4-3": "Airport Operations",
    "4-4": "ATC Clearances and Aircraft Separation",
    "4-5": "Surveillance Systems",
}
AIM_URL = "https://www.faa.gov/air_traffic/publications/atpubs/aim_html/chap4_section_{}.html"

MAX_WORDS = 220      # passage length: long enough for context, short enough to cite precisely
OVERLAP_WORDS = 40   # so a sentence cut at a boundary still appears whole in one passage
ROWS_PER_PASSAGE = 8

# One line per results file: what it is, so a search for the idea finds the numbers.
RESULT_TITLES = {
    "split_summary": "Data splits: train, calibration and test weeks (days, aircraft, tracks, flight hours)",
    "filters": "Single-target filters CV, CA, IMM: filtering error, NEES consistency, prediction error 10/30/60 s",
    "filters_tuning": "Filter process-noise tuning grid on the training week",
    "multitarget": "Multi-target tracker GOSPA, localisation error, missed and false tracks, IMM vs CV",
    "benchmark": "Benchmark against Stone Soup (Dstl): GOSPA, track count, runtime",
    "motion_model": "Learned motion model vs CV and IMM: median and p90 prediction error at 10, 30, 60 s",
    "conformal": "Conformal prediction cones: coverage and radius, fixed vs adaptive, straight vs turning",
    "flags": "Odd-manoeuvre flags: detection rate and false alarms per flight hour",
    "flags_sweep": "Flag threshold sweep: false alarms per hour vs detection rate per detector and manoeuvre",
    "flags_detection": "Flag detection results per injected manoeuvre",
    "stress": "Stress test: GOSPA under lower detection probability, more clutter, worse bearing, slower scan",
    "fusion": "Two-radar fusion: covariance intersection vs naive fusion, GOSPA, missed share, NEES",
}


@dataclass
class Passage:
    id: str
    source: str      # "aim", "doc" or "result"
    title: str
    text: str
    url: str = ""


# ---------- splitting text into passages ----------

def split_words(text, max_words=MAX_WORDS, overlap=OVERLAP_WORDS):
    """Cut text into overlapping windows of words."""
    words = text.split()
    if len(words) <= max_words:
        return [" ".join(words)] if words else []
    step = max_words - overlap
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words) - overlap, step)]


class _TextLines(HTMLParser):
    """Turn HTML into lines of plain text, one per block element."""
    BLOCKS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "table", "section"}

    def __init__(self):
        super().__init__()
        self.lines, self._buf, self._skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "header", "footer"):
            self._skip += 1
        if tag in self.BLOCKS:
            self._flush()

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "header", "footer"):
            self._skip = max(0, self._skip - 1)
        if tag in self.BLOCKS:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)

    def _flush(self):
        line = " ".join("".join(self._buf).split())
        if line:
            self.lines.append(line)
        self._buf = []


PARAGRAPH_HEAD = re.compile(r"^(4-\d-\d+)\.\s+(.+)$")


def aim_passages(section, raw_html):
    """Split one AIM section page into its numbered paragraphs (4-3-3 etc.), then into passages."""
    parser = _TextLines()
    parser.feed(html.unescape(raw_html))
    parser._flush()
    paragraphs, current = [], None
    for line in parser.lines:
        m = PARAGRAPH_HEAD.match(line)
        if m and m.group(1).startswith(section + "-"):
            current = [m.group(1), m.group(2), []]
            paragraphs.append(current)
        elif current is not None:
            current[2].append(line)
    out = []
    for number, title, body in paragraphs:
        url = AIM_URL.format(section.split("-")[1]) + "#" + number
        for k, chunk in enumerate(split_words(" ".join(body))):
            out.append(Passage(f"aim:{number}#{k + 1}", "aim", f"AIM {number}. {title}", chunk, url))
    return out


def doc_passages(path):
    """Split a markdown note on its '## ' headings."""
    name = Path(path).stem
    text = Path(path).read_text()
    out = []
    for block in re.split(r"(?m)^## ", text)[1:]:
        heading, _, body = block.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        for k, chunk in enumerate(split_words(body)):
            pid = f"doc:{name}#{slug}" + (f"-{k + 1}" if k else "")
            out.append(Passage(pid, "doc", heading.strip(), chunk, f"docs/knowledge/{name}.md"))
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"
    return str(v)


def result_passages(path):
    """Render a results CSV as short 'column = value' sentences, a few rows per passage."""
    name = Path(path).stem
    table = pd.read_csv(path)
    title = RESULT_TITLES.get(name, name.replace("_", " "))
    out = []
    for k, start in enumerate(range(0, len(table), ROWS_PER_PASSAGE)):
        rows = table.iloc[start:start + ROWS_PER_PASSAGE]
        lines = ["; ".join(f"{c} = {_fmt(v)}" for c, v in row.items() if pd.notna(v)) + "."
                 for _, row in rows.iterrows()]
        out.append(Passage(f"result:{name}#{k + 1}", "result", title,
                           f"From results/{name}.csv. " + " ".join(lines), f"results/{name}.csv"))
    return out


def build_corpus(aim_dir=AIM_DIR, knowledge_dir=KNOWLEDGE_DIR, results_dir=RESULTS_DIR):
    passages = []
    for section in AIM_SECTIONS:
        page = Path(aim_dir) / f"aim_{section}.html"
        if page.exists():
            passages += aim_passages(section, page.read_text(errors="replace"))
    for path in sorted(Path(knowledge_dir).glob("*.md")):
        passages += doc_passages(path)
    for path in sorted(Path(results_dir).glob("*.csv")):
        passages += result_passages(path)
    ids = [p.id for p in passages]
    assert len(ids) == len(set(ids)), "passage ids must be unique"
    return passages


def save_corpus(passages, path=CORPUS_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in passages:
            f.write(json.dumps(asdict(p)) + "\n")


def load_corpus(path=CORPUS_FILE):
    with Path(path).open() as f:
        return [Passage(**json.loads(line)) for line in f]


# ---------- BM25 keyword search ----------

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the
this to was were will with which when what how do does can should would""".split())


def tokenize(text):
    """Lower-case words and numbers; keeps things like 4-3-3, 0.99 and gospa."""
    return [t for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25. A word counts for more when it is rare across the library (idf),
    with diminishing returns for repeats (k1), and long passages are not favoured
    just for being long (b)."""

    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages, self.k1, self.b = passages, k1, b
        self.docs = [Counter(tokenize(p.title + " " + p.text)) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for w in q:
                f = d.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out

    def search(self, query, k=5):
        s = self.scores(query)
        best = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [(self.passages[i], s[i]) for i in best if s[i] > 0]