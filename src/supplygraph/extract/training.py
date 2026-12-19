"""Data side of the trained supplier extractor (no torch here, so CI tests all of it).

The trained extractor is one token classifier that does NER and relation-to-filer typing in a
single pass: every company mention in a passage is tagged SUPPLIER (the filer obtains goods or
services from it) or ORG (any other company), the rest O. Its spans then go through the same
grounding, alias and name -> LEI steps as the rule and Claude extractors.

Labels come from a teacher (an LLM running the Claude extractor's prompt, extract/teacher.py)
over the annual reports of *training filers* — companies disjoint from the gold-set filers, so
the hand-labelled gold set stays an untouched test set. `assert_disjoint` enforces that.

Teacher labels are per entity, not per occurrence: if the teacher calls Samsung a SUPPLIER,
every occurrence of "Samsung" in that passage is tagged SUPPLIER, even one in a competitor
sentence. That matches what is evaluated (one edge per filer and supplier) but is label noise
at token level; docs/extraction.md discusses it.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from supplygraph.extract.suppliers import Relation, canonical
from supplygraph.extract.text import is_self, split_sentences
from supplygraph.ingest.sec import Filer

SUPPLIER = "SUPPLIER"
ORG = "ORG"
LABELS = ("O", "B-SUPPLIER", "I-SUPPLIER", "B-ORG", "I-ORG")
LABEL_ID = {name: i for i, name in enumerate(LABELS)}
IGNORE = -100  # PyTorch's cross-entropy ignore index: special tokens and the filer segment
MIN_NAME_CHARS = 2


class LeakageError(ValueError):
    """A training filer is also a gold-set filer: the test set would leak into training."""


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    label: str
    score: float = 1.0

    def text(self, passage: str) -> str:
        return passage[self.start:self.end]


# --- training filers -----------------------------------------------------------------------

def read_training_filers(path: Path) -> list[Filer]:
    """CSV with cik, ticker, name. Training filers need no LEI: their filings are only text
    to learn from, never loaded into the graph."""
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    bad = [r for r in rows if not r.get("cik", "").strip().isdigit() or not r.get("name")]
    if bad:
        raise ValueError(f"Invalid rows in {path}: {bad[:3]}")
    filers = [Filer("", str(int(r["cik"])), r["name"].strip()) for r in rows]
    dupes = sorted({f.cik for f in filers if sum(g.cik == f.cik for g in filers) > 1})
    if dupes:
        raise ValueError(f"Duplicate CIKs in {path}: {dupes}")
    return filers


def assert_disjoint(train_ciks: Iterable[str], gold_ciks: Iterable[str]) -> None:
    overlap = sorted({str(int(c)) for c in train_ciks} & {str(int(c)) for c in gold_ciks})
    if overlap:
        raise LeakageError(f"Training filers overlap the gold-set filers: {overlap}")


def is_dev_filer(cik: str, dev_percent: int = 15) -> bool:
    """Stable train/dev split by filer (never by passage: passages of one 10-K share
    boilerplate, so a passage split would leak)."""
    digest = hashlib.sha1(f"supplygraph-extract-dev:{int(cik)}".encode()).hexdigest()
    return int(digest[:8], 16) % 100 < dev_percent


# --- teacher labels -> character spans ----------------------------------------------------

def is_named_company(name: str) -> bool:
    """A graph edge needs a company that can be resolved to an LEI, so "third-party
    manufacturers" or "our contract manufacturers" is not a supplier mention, however true.
    The teacher labels such phrases SUPPLIER (49 of its 478 training supplier labels), which
    taught the student to tag them; a name needs at least one capitalised word or digit."""
    return any(word[:1].isupper() or word[:1].isdigit() for word in name.split())


def _occurrences(text: str, name: str) -> list[tuple[int, int]]:
    pattern = re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])")
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def char_spans(text: str, relations: Iterable[Relation],
               filer_names: Sequence[str]) -> list[Span]:
    """Every occurrence of every company the teacher named (by name or alias), labelled
    SUPPLIER or ORG. Names that do not occur verbatim are skipped (the teacher paraphrased
    them, so there is nothing to tag); the filer itself is never tagged. Overlaps keep the
    longer span, then SUPPLIER over ORG."""
    candidates: list[Span] = []
    for rel in relations:
        label = SUPPLIER if rel.relationship == "SUPPLIER" else ORG
        for name in {n.strip() for n in (rel.name, rel.alias) if n}:
            if (len(name) < MIN_NAME_CHARS or is_self(name, filer_names)
                    or not is_named_company(name)):
                continue
            candidates += [Span(s, e, label) for s, e in _occurrences(text, name)]
    candidates.sort(key=lambda s: (-(s.end - s.start), s.label != SUPPLIER, s.start))
    kept: list[Span] = []
    for span in candidates:
        if all(span.end <= k.start or span.start >= k.end for k in kept):
            kept.append(span)
    return sorted(kept)


# --- character spans <-> token labels ------------------------------------------------------

def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """SentencePiece tokens ("▁Samsung") may report an offset that includes the space."""
    while start < end and text[start].isspace():
        start += 1
    return start, end


def bio_labels(text: str, offsets: Sequence[tuple[int, int]],
               sequence_ids: Sequence[int | None], spans: Sequence[Span],
               passage_segment: int = 1) -> list[int]:
    """Token label ids for one tokenized window. Tokens outside the passage segment (special
    tokens, the filer name) get IGNORE so they never contribute to the loss."""
    labels = []
    opened: set[int] = set()
    for (start, end), seq in zip(offsets, sequence_ids, strict=True):
        if seq != passage_segment or end <= start:
            labels.append(IGNORE)
            continue
        start, end = _trimmed(text, start, end)
        if end <= start:
            labels.append(LABEL_ID["O"])
            continue
        hit = next((i for i, s in enumerate(spans) if start < s.end and end > s.start), None)
        if hit is None:
            labels.append(LABEL_ID["O"])
            continue
        prefix = "I" if hit in opened else "B"
        opened.add(hit)
        labels.append(LABEL_ID[f"{prefix}-{spans[hit].label}"])
    return labels


def decode(text: str, offsets: Sequence[tuple[int, int]], sequence_ids: Sequence[int | None],
           token_probs: Sequence[Sequence[float]], passage_segment: int = 1) -> list[Span]:
    """Token label distributions (one row over LABELS per token) -> character spans.

    Boundaries first, type second: a token belongs to an entity if P(not O) > 0.5, and a new
    entity starts where P(B-*) > P(I-*). The whole span then gets the type with more summed
    probability (SUPPLIER vs ORG), and its score is the mean probability of that type. Taking
    the per-token argmax instead splits a name the model is unsure about into pieces of both
    types ("Samsung" ORG + "Electronics Co., Ltd." SUPPLIER), which then match nothing."""
    b_sup, i_sup = LABEL_ID["B-SUPPLIER"], LABEL_ID["I-SUPPLIER"]
    b_org, i_org = LABEL_ID["B-ORG"], LABEL_ID["I-ORG"]
    spans: list[Span] = []
    cur: list | None = None  # [start, end, supplier probs, org probs]

    def close() -> None:
        nonlocal cur
        if cur is not None:
            sup, org = sum(cur[2]), sum(cur[3])
            label, mass = (SUPPLIER, cur[2]) if sup > org else (ORG, cur[3])
            spans.append(Span(cur[0], cur[1], label, sum(mass) / len(mass)))
            cur = None

    for (start, end), seq, row in zip(offsets, sequence_ids, token_probs, strict=True):
        if seq != passage_segment or end <= start:
            close()
            continue
        start, end = _trimmed(text, start, end)
        if end <= start:
            continue
        if row[LABEL_ID["O"]] >= 0.5:
            close()
            continue
        p_sup, p_org = row[b_sup] + row[i_sup], row[b_org] + row[i_org]
        if cur is not None and row[b_sup] + row[b_org] <= row[i_sup] + row[i_org]:
            cur[1] = end
            cur[2].append(p_sup)
            cur[3].append(p_org)
        else:
            close()
            cur = [start, end, [p_sup], [p_org]]
    close()
    return spans


def merge_windows(spans: Iterable[Span]) -> list[Span]:
    """Overlapping windows predict the same mention twice: keep, for each set of overlapping
    spans, the highest-scoring one."""
    kept: list[Span] = []
    for span in sorted(spans, key=lambda s: (-s.score, s.start)):
        if all(span.end <= k.start or span.start >= k.end for k in kept):
            kept.append(span)
    return sorted(kept)


def evidence_sentence(text: str, span: Span) -> str | None:
    """The sentence containing the span, copied from the passage (so grounding holds)."""
    name = span.text(text)
    pos = 0
    for sentence in split_sentences(text):
        at = text.find(sentence, pos)
        if at < 0:
            continue
        pos = at
        if at <= span.start and span.end <= at + len(sentence) and name in sentence:
            return sentence
    return None


def supplier_names(text: str, spans: Iterable[Span], filer_names: Sequence[str],
                   aliases: Mapping[str, str], threshold: float = 0.5
                   ) -> list[tuple[str, str, str]]:
    """(canonical name, name as written, evidence) for each SUPPLIER span above threshold."""
    out = []
    for span in spans:
        if span.label != SUPPLIER or span.score < threshold:
            continue
        written = span.text(text).strip()
        if len(written) < MIN_NAME_CHARS or not is_named_company(written):
            continue
        name = canonical(written, aliases)
        if is_self(name, filer_names) or is_self(written, filer_names):
            continue
        evidence = evidence_sentence(text, span)
        if evidence is None:
            continue
        out.append((name, written, evidence))
    return out
