"""GLEIF Level-2 relationship graph as a link-prediction benchmark (no torch here).

Triples (child, relationship, parent) come from GLEIF's relationship-record golden copy: who
consolidates a legal entity (directly / ultimately), which fund manager runs a fund, which
umbrella a sub-fund belongs to, whose branch an entity is, which master fund a feeder feeds.
The query is always the tail: "given an entity and a relationship type, who is on the other
end?" (who owns / manages this entity).

Evaluation is the standard *filtered* ranking: for a test triple (h, r, t) every entity is a
candidate, and other true tails of (h, r) — from train, valid or test — are removed before
ranking t. Ties count half (an all-zero scorer gets the expected random rank, not rank 1).

Baselines a learned model must beat, because this graph has shortcuts:
* popularity — tails ranked by how often they are a tail of r in train (big fund managers);
* copy rule  — entities already linked to h by *another* relationship first, then
               popularity: "the direct parent is often also the ultimate parent". A random
               triple split puts one of such a pair in train and the other in test, so a
               model can look good just by learning this; the rule shows how much that is.
"""

from __future__ import annotations

import csv
import io
import random
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from supplygraph.ingest.gleif import is_valid_lei

Triple = tuple[str, str, str]  # (head LEI, relationship type, tail LEI)
IdTriple = tuple[int, int, int]

GOLDEN_COPY_URL = "https://goldencopy.gleif.org/api/v2/golden-copies/publishes/latest"
ACTIVE = "ACTIVE"


def download_rr_golden_copy(out_dir: Path, user_agent: str,
                            client: httpx.Client | None = None) -> tuple[Path, str]:
    """The latest relationship-record golden copy (CSV, zipped; ~25 MB). Returns (path,
    publish date). Written atomically; a file of that publish date already on disk is kept."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": user_agent}, timeout=300.0,
                                    follow_redirects=True)
    try:
        meta = client.get(GOLDEN_COPY_URL)
        meta.raise_for_status()
        data = meta.json()["data"]
        url = data["rr"]["full_file"]["csv"]["url"]
        published = str(data.get("publish_date", ""))[:10]
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"rr-{published or 'latest'}.csv.zip"
        if target.exists() and target.stat().st_size > 0 and published:
            return target, published
        tmp = target.with_suffix(".part")
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        tmp.replace(target)
        return target, published
    finally:
        if own:
            client.close()


def latest_rr_file(out_dir: Path) -> Path:
    files = sorted(out_dir.glob("rr-*.csv.zip"))
    if not files:
        raise FileNotFoundError(f"No GLEIF relationship file in {out_dir}; "
                                "run `ingest-gleif-rr` first")
    return files[-1]


def read_rr_triples(zip_path: Path) -> list[Triple]:
    """ACTIVE LEI-to-LEI relationships from the golden-copy CSV, de-duplicated, sorted."""
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as raw:
            return parse_rr_csv(io.TextIOWrapper(raw, encoding="utf-8", newline=""))


def parse_rr_csv(lines: Iterable[str]) -> list[Triple]:
    triples = set()
    for row in csv.DictReader(lines):
        if row["Relationship.RelationshipStatus"] != ACTIVE:
            continue
        if (row["Relationship.StartNode.NodeIDType"] != "LEI"
                or row["Relationship.EndNode.NodeIDType"] != "LEI"):
            continue
        head = row["Relationship.StartNode.NodeID"].strip()
        tail = row["Relationship.EndNode.NodeID"].strip()
        if head == tail or not (is_valid_lei(head) and is_valid_lei(tail)):
            continue
        triples.add((head, row["Relationship.RelationshipType"].strip(), tail))
    return sorted(triples)


@dataclass
class Dataset:
    entities: list[str]
    relations: list[str]
    train: list[IdTriple]
    valid: list[IdTriple]
    test: list[IdTriple]
    dropped_unseen: int = 0
    # (h, r) -> every true tail in train + valid + test, for filtered ranking
    known: dict[tuple[int, int], set[int]] = field(default_factory=dict)

    def summary(self) -> dict:
        return {"entities": len(self.entities), "relations": len(self.relations),
                "train": len(self.train), "valid": len(self.valid), "test": len(self.test),
                "moved_to_train_unseen_entity": self.dropped_unseen}


def split(triples: Sequence[Triple], valid_frac: float = 0.05, test_frac: float = 0.05,
          seed: int = 0) -> Dataset:
    """Random triple split. Valid/test triples whose head or tail never occurs in train are
    moved to train: an embedding model cannot rank an entity it has never seen
    (transductive setting), and keeping them would only measure that."""
    if not 0 <= valid_frac + test_frac < 1:
        raise ValueError("valid_frac + test_frac must be in [0, 1)")
    entities = sorted({t[0] for t in triples} | {t[2] for t in triples})
    relations = sorted({t[1] for t in triples})
    eid = {e: i for i, e in enumerate(entities)}
    rid = {r: i for i, r in enumerate(relations)}
    ids = [(eid[h], rid[r], eid[t]) for h, r, t in triples]
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_valid, n_test = int(len(ids) * valid_frac), int(len(ids) * test_frac)
    valid, test, train = ids[:n_valid], ids[n_valid:n_valid + n_test], ids[n_valid + n_test:]

    seen = {h for h, _, _ in train} | {t for _, _, t in train}
    moved = 0
    kept_valid, kept_test = [], []
    for part, kept in ((valid, kept_valid), (test, kept_test)):
        for h, r, t in part:
            if h in seen and t in seen:
                kept.append((h, r, t))
            else:
                train.append((h, r, t))
                seen.update((h, t))
                moved += 1
    known: dict[tuple[int, int], set[int]] = defaultdict(set)
    for h, r, t in ids:
        known[(h, r)].add(t)
    return Dataset(entities, relations, sorted(train), sorted(kept_valid), sorted(kept_test),
                   moved, dict(known))


# --- ranking metrics ----------------------------------------------------------------------

def summarize_ranks(ranks: Sequence[float]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"queries": 0, "mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0,
                "mean_rank": 0.0}
    return {"queries": n,
            "mrr": round(sum(1 / r for r in ranks) / n, 4),
            "hits@1": round(sum(r <= 1 for r in ranks) / n, 4),
            "hits@3": round(sum(r <= 3 for r in ranks) / n, 4),
            "hits@10": round(sum(r <= 10 for r in ranks) / n, 4),
            "mean_rank": round(sum(ranks) / n, 1)}


def rank_from_counts(higher: int, ties: int) -> float:
    """Rank of the target given how many (filtered) candidates score strictly higher and how
    many tie with it (target excluded): ties count half."""
    return 1 + higher + ties / 2


# --- baselines ----------------------------------------------------------------------------

class _SortedCounts:
    """Rank queries against a fixed score vector (counts) in O(log n)."""

    def __init__(self, counts: dict[int, float], n_entities: int) -> None:
        self.counts = counts
        zeros = n_entities - len(counts)
        self.values = sorted([0.0] * zeros + list(counts.values()))

    def higher_and_ties(self, value: float) -> tuple[int, int]:
        lo, hi = bisect_left(self.values, value), bisect_right(self.values, value)
        return len(self.values) - hi, hi - lo


def popularity_ranks(ds: Dataset, queries: Sequence[IdTriple]) -> list[float]:
    by_rel: dict[int, Counter] = defaultdict(Counter)
    for _, r, t in ds.train:
        by_rel[r][t] += 1
    tables = {r: _SortedCounts(dict(c), len(ds.entities)) for r, c in by_rel.items()}
    ranks = []
    for h, r, t in queries:
        table = tables.get(r) or _SortedCounts({}, len(ds.entities))
        s_t = table.counts.get(t, 0.0)
        higher, ties = table.higher_and_ties(s_t)
        ties -= 1  # the target itself
        for other in ds.known.get((h, r), ()):
            if other == t:
                continue
            s = table.counts.get(other, 0.0)
            higher -= s > s_t
            ties -= s == s_t
        ranks.append(rank_from_counts(higher, ties))
    return ranks


def copy_rule_ranks(ds: Dataset, queries: Sequence[IdTriple]) -> list[float]:
    """Entities linked to h by another relationship in train rank first (by popularity among
    themselves), then everything else by popularity."""
    by_rel: dict[int, Counter] = defaultdict(Counter)
    linked: dict[int, set[tuple[int, int]]] = defaultdict(set)  # h -> {(r, t)}
    for h, r, t in ds.train:
        by_rel[r][t] += 1
        linked[h].add((r, t))
    tables = {r: _SortedCounts(dict(c), len(ds.entities)) for r, c in by_rel.items()}
    ranks = []
    for h, r, t in queries:
        table = tables.get(r) or _SortedCounts({}, len(ds.entities))
        filtered = ds.known.get((h, r), set()) - {t}
        boosted = {t2 for r2, t2 in linked.get(h, ()) if r2 != r} - filtered
        pop = table.counts.get
        s_t = pop(t, 0.0)
        if t in boosted:
            higher = sum(pop(b, 0.0) > s_t for b in boosted if b != t)
            ties = sum(pop(b, 0.0) == s_t for b in boosted if b != t)
        else:
            higher, ties = table.higher_and_ties(s_t)
            ties -= 1
            for other in filtered | boosted:  # remove from the popularity count ...
                s = pop(other, 0.0)
                higher -= s > s_t
                ties -= s == s_t
            higher += len(boosted)  # ... and put the boosted ones above the target
        ranks.append(rank_from_counts(higher, ties))
    return ranks


class TwoHopRules:
    """A small rule miner: candidates t' for (h, r, ?) supported by
    * copy:    (h, r', t') with r' != r                       (direct parent = ultimate parent)
    * path:    (h, r1, x), (x, r, t')                         (my umbrella's manager)
    * sibling: (h, r1, x), (s, r1, x), (s, r, t'), s != h     (my sister sub-funds' manager)
    each counted once per supporting fact, over the train triples only."""

    def __init__(self, train: Sequence[IdTriple]) -> None:
        self.out: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        self.into: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        for h, r, t in train:
            self.out[h][r].add(t)
            self.into[t][r].add(h)
        self._siblings: dict[tuple[int, int, int], Counter] = {}

    def _sibling_tails(self, x: int, r1: int, r: int) -> Counter:
        key = (x, r1, r)
        if key not in self._siblings:
            self._siblings[key] = Counter(t2 for s in self.into[x].get(r1, ())
                                          for t2 in self.out[s].get(r, ()))
        return self._siblings[key]

    def support(self, h: int, r: int) -> Counter:
        out, into = self.out, self.into
        support: Counter = Counter()
        own = out[h].get(r, set()) if h in out else set()
        for r1, xs in list(out.get(h, {}).items()):
            for x in xs:
                if r1 != r:
                    support[x] += 1
                if x in out:
                    support.update(out[x].get(r, ()))
                if x in into:
                    support.update(self._sibling_tails(x, r1, r))
                    support.subtract(own)  # h's own facts are not sibling evidence
        return Counter({c: n for c, n in support.items() if n > 0 and c != h})


def two_hop_rule_ranks(ds: Dataset, queries: Sequence[IdTriple]) -> list[float]:
    """TwoHopRules candidates ranked by the number of supporting facts, then popularity; then
    all other entities by popularity. If an embedding model beats this, it learned more than
    these patterns."""
    pop_by_rel: dict[int, Counter] = defaultdict(Counter)
    for _, r, t in ds.train:
        pop_by_rel[r][t] += 1
    tables = {r: _SortedCounts(dict(c), len(ds.entities)) for r, c in pop_by_rel.items()}
    rules = TwoHopRules(ds.train)
    ranks = []
    for h, r, t in queries:
        table = tables.get(r) or _SortedCounts({}, len(ds.entities))
        pop = table.counts.get
        filtered = ds.known.get((h, r), set()) - {t}
        support = Counter({c: n for c, n in rules.support(h, r).items() if c not in filtered})
        key_t = (support.get(t, 0), pop(t, 0.0))
        if key_t[0] > 0:
            higher = sum((n, pop(c, 0.0)) > key_t for c, n in support.items() if c != t)
            ties = sum((n, pop(c, 0.0)) == key_t for c, n in support.items() if c != t)
        else:
            higher, ties = table.higher_and_ties(key_t[1])
            ties -= 1
            for other in filtered | set(support):
                s = pop(other, 0.0)
                higher -= s > key_t[1]
                ties -= s == key_t[1]
            higher += len(support)
        ranks.append(rank_from_counts(higher, ties))
    return ranks


BASELINES: dict[str, Callable[[Dataset, Sequence[IdTriple]], list[float]]] = {
    "popularity": popularity_ranks,
    "copy_rule": copy_rule_ranks,
    "two_hop_rule": two_hop_rule_ranks,
}


def per_relation(ds: Dataset, queries: Sequence[IdTriple], ranks: Sequence[float]) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for (_, r, _), rank in zip(queries, ranks, strict=True):
        groups[ds.relations[r]].append(rank)
    return {rel: summarize_ranks(rs) for rel, rs in sorted(groups.items())}
