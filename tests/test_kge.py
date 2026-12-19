"""KG-embedding benchmark on GLEIF relationships: parsing, split, filtered ranking, baselines
(hand-computed ranks on toy graphs), golden-copy download (MockTransport), and — where torch
is installed — the embedding models themselves."""

from __future__ import annotations

import io
import json
import zipfile

import httpx
import pytest

from conftest import make_lei
from supplygraph.kge import data
from supplygraph.kge.data import (
    Dataset,
    copy_rule_ranks,
    popularity_ranks,
    rank_from_counts,
    split,
    summarize_ranks,
    two_hop_rule_ranks,
)

HEADER = ("Relationship.StartNode.NodeID,Relationship.StartNode.NodeIDType,"
          "Relationship.EndNode.NodeID,Relationship.EndNode.NodeIDType,"
          "Relationship.RelationshipType,Relationship.RelationshipStatus\n")


def rr_csv(rows: list[tuple]) -> str:
    return HEADER + "".join(",".join(r) + "\n" for r in rows)


def toy(train: list[tuple], test: list[tuple], extra_known: list[tuple] = ()) -> Dataset:
    """A dataset with entity/relation ids given directly; `known` covers train + test."""
    entities = sorted({x for h, _, t in [*train, *test, *extra_known] for x in (h, t)})
    relations = sorted({r for _, r, _ in [*train, *test, *extra_known]})
    known: dict = {}
    for h, r, t in [*train, *test, *extra_known]:
        known.setdefault((h, r), set()).add(t)
    return Dataset([str(e) for e in range(max(entities) + 1)],
                   [str(r) for r in range(max(relations) + 1)], list(train), [], list(test),
                   0, known)


# --- parsing and split ----------------------------------------------------------------------

def test_parse_rr_csv_keeps_active_lei_to_lei_relationships_once() -> None:
    a, b, c = make_lei("A" * 18), make_lei("B" * 18), make_lei("C" * 18)
    rows = [
        (a, "LEI", b, "LEI", "IS_DIRECTLY_CONSOLIDATED_BY", "ACTIVE"),
        (a, "LEI", b, "LEI", "IS_DIRECTLY_CONSOLIDATED_BY", "ACTIVE"),  # duplicate
        (a, "LEI", c, "LEI", "IS_ULTIMATELY_CONSOLIDATED_BY", "INACTIVE"),
        (a, "LEI", "123", "BIC", "IS_FUND-MANAGED_BY", "ACTIVE"),
        (a, "LEI", a, "LEI", "IS_SUBFUND_OF", "ACTIVE"),  # self loop
        (b, "LEI", "NOT-A-LEI", "LEI", "IS_FEEDER_TO", "ACTIVE"),
    ]
    assert data.parse_rr_csv(io.StringIO(rr_csv(rows))) == [
        (a, "IS_DIRECTLY_CONSOLIDATED_BY", b)]


def test_read_rr_triples_from_the_zipped_golden_copy(tmp_path) -> None:
    a, b = make_lei("A" * 18), make_lei("B" * 18)
    path = tmp_path / "rr-2026-12-19.csv.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("x-rr-golden-copy.csv",
                    rr_csv([(a, "LEI", b, "LEI", "IS_FUND-MANAGED_BY", "ACTIVE")]))
    assert data.read_rr_triples(path) == [(a, "IS_FUND-MANAGED_BY", b)]
    assert data.latest_rr_file(tmp_path) == path


def test_latest_rr_file_missing_says_what_to_run(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="ingest-gleif-rr"):
        data.latest_rr_file(tmp_path)


def test_split_moves_triples_with_unseen_entities_to_train_and_is_reproducible() -> None:
    hub = [(f"E{i}", "R", "HUB") for i in range(200)]
    lone = [("X", "R", "Y")]  # X and Y occur nowhere else: never rankable
    ds = split([*hub, *lone], valid_frac=0.1, test_frac=0.1, seed=3)
    seen = {h for h, _, _ in ds.train} | {t for _, _, t in ds.train}
    for h, _, t in ds.valid + ds.test:
        assert h in seen and t in seen
    xid, yid = ds.entities.index("X"), ds.entities.index("Y")
    assert (xid, 0, yid) in ds.train
    assert len(ds.train) + len(ds.valid) + len(ds.test) == 201
    assert split([*hub, *lone], 0.1, 0.1, seed=3).test == ds.test
    with pytest.raises(ValueError):
        split(hub, valid_frac=0.6, test_frac=0.5)


# --- metrics --------------------------------------------------------------------------------

def test_ties_count_half_so_a_constant_scorer_gets_the_random_rank() -> None:
    assert rank_from_counts(0, 0) == 1
    assert rank_from_counts(2, 4) == 5  # 2 above, 4 tied -> expected position 1 + 2 + 2
    m = summarize_ranks([1, 2, 4, 20])
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0.25 + 0.05) / 4, abs=1e-4)
    assert (m["hits@1"], m["hits@3"], m["hits@10"]) == (0.25, 0.5, 0.75)
    assert summarize_ranks([])["queries"] == 0


# --- baselines on hand-checked toy graphs ---------------------------------------------------

def test_popularity_ranks_are_filtered() -> None:
    # relation 0: entity 10 is the tail 3x, 11 twice, 12 once. 13 entities in total (0..12).
    train = [(1, 0, 10), (2, 0, 10), (3, 0, 10), (4, 0, 11), (5, 0, 11), (6, 0, 12)]
    # query (7, 0, 11); 10 is also a true tail of (7, 0) -> filtered out, so 11 ranks first.
    ds = toy(train, [(7, 0, 11)], extra_known=[(7, 0, 10)])
    assert popularity_ranks(ds, ds.test) == [1.0]
    # without the filter 10 would be above it
    ds2 = toy(train, [(7, 0, 11)])
    assert popularity_ranks(ds2, ds2.test) == [2.0]


def test_popularity_ties_among_unseen_tails() -> None:
    train = [(1, 0, 2)]
    ds = toy(train, [(3, 0, 4)])  # 4 never a tail: tied at 0 with 0, 1, 3 (and 4 itself)
    # entities 0..4; scores: 2 -> 1, others 0. Above: 1; ties (excl. target): 3.
    assert popularity_ranks(ds, ds.test) == [1 + 1 + 3 / 2]


def test_copy_rule_puts_entities_linked_by_another_relation_first() -> None:
    # 0 = DIRECT, 1 = ULTIMATE. Entity 5 is ultimately consolidated by 9 (train); the test
    # asks for its direct parent, which is 9 too. 8 is the most popular direct parent.
    train = [(1, 0, 8), (2, 0, 8), (3, 0, 8), (5, 1, 9), (4, 0, 9)]
    ds = toy(train, [(5, 0, 9)])
    assert copy_rule_ranks(ds, ds.test) == [1.0]
    assert popularity_ranks(ds, ds.test) == [2.0]
    # a target the rule does not propose ranks below every proposed entity
    ds2 = toy(train, [(5, 0, 8)])
    assert copy_rule_ranks(ds2, ds2.test) == [2.0]


def test_two_hop_rule_finds_the_sister_sub_funds_manager() -> None:
    # 0 = SUBFUND_OF, 1 = FUND-MANAGED_BY. Sub-funds 1, 2, 3 of umbrella 10; 2 and 3 are
    # managed by 20. Manager 21 manages many other funds (more popular).
    train = [(1, 0, 10), (2, 0, 10), (3, 0, 10), (2, 1, 20), (3, 1, 20),
             (4, 1, 21), (5, 1, 21), (6, 1, 21), (7, 1, 21)]
    ds = toy(train, [(1, 1, 20)])
    assert popularity_ranks(ds, ds.test)[0] > 1
    assert copy_rule_ranks(ds, ds.test)[0] > 1
    assert two_hop_rule_ranks(ds, ds.test) == [1.0]


def test_two_hop_rule_follows_a_path_through_the_parent() -> None:
    # 0 = DIRECT, 1 = ULTIMATE. 1 -> direct parent 2 -> ultimate parent 3: ask 1's ultimate.
    train = [(1, 0, 2), (2, 1, 3), (4, 1, 5), (6, 1, 5), (7, 1, 5)]
    ds = toy(train, [(1, 1, 3)])
    # 2 (copy) and 3 (path) are both proposed with one support each; 3 is more popular.
    assert two_hop_rule_ranks(ds, ds.test) == [1.0]


def test_two_hop_rule_does_not_count_the_query_entity_as_its_own_sibling() -> None:
    # 1's own known manager 30 (train) must not become sibling evidence for (1, 1, ?).
    train = [(1, 0, 10), (2, 0, 10), (1, 1, 30), (2, 1, 20)]
    ds = toy(train, [(1, 1, 20)], extra_known=[(1, 1, 30)])
    assert two_hop_rule_ranks(ds, ds.test) == [1.0]


# --- golden-copy download -------------------------------------------------------------------

def test_download_rr_golden_copy_follows_the_publish_metadata(tmp_path) -> None:
    payload = b"zip-bytes"
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("/publishes/latest"):
            return httpx.Response(200, json={"data": {
                "publish_date": "2026-12-19 00:00:00",
                "rr": {"full_file": {"csv": {"url": "https://files.example/rr.csv.zip"}}}}})
        return httpx.Response(200, content=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    path, published = data.download_rr_golden_copy(tmp_path, "ua", client)
    assert (path.name, published, path.read_bytes()) == ("rr-2026-12-19.csv.zip",
                                                        "2026-12-19", payload)
    assert not list(tmp_path.glob("*.part"))
    data.download_rr_golden_copy(tmp_path, "ua", client)  # same publish: not fetched again
    assert calls.count("https://files.example/rr.csv.zip") == 1


def test_download_rr_golden_copy_raises_on_http_errors(tmp_path) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(httpx.HTTPStatusError):
        data.download_rr_golden_copy(tmp_path, "ua", client)
    assert not list(tmp_path.glob("rr-*"))


# --- embedding models (torch) ---------------------------------------------------------------

def _hub_graph():
    """Funds 0..39 in four families; each family's funds share an umbrella and a manager."""
    triples = []
    for f in range(40):
        fam = f % 4
        triples += [(f"F{f}", "SUBFUND_OF", f"U{fam}"), (f"F{f}", "FUND-MANAGED_BY", f"M{fam}")]
    return triples


def test_complex_learns_a_toy_graph_and_ranks_are_filtered() -> None:
    pytest.importorskip("torch")
    from supplygraph.kge.model import KgeConfig, evaluate, filtered_ranks, train

    ds = split(_hub_graph(), valid_frac=0.0, test_frac=0.1, seed=1)
    model, history = train(ds, KgeConfig(model="complex", rank=16, epochs=150,
                                         batch_size=64, lr=0.1, reg=1e-3, device="cpu"))
    assert history[-1]["loss"] < history[0]["loss"]
    assert evaluate(model, ds, ds.test)["mrr"] > 0.9
    # filtering: a second true tail of the same query must not push the target down
    h, r, t = ds.test[0]
    ds.known[(h, r)] = ds.known[(h, r)] | {t + 1 if t + 1 < len(ds.entities) else t - 1}
    assert filtered_ranks(model, ds, [ds.test[0]])[0] <= filtered_ranks(model, ds, ds.test)[0]


def test_distmult_is_symmetric_complex_is_not() -> None:
    torch = pytest.importorskip("torch")
    from supplygraph.kge.model import KgeConfig, KgeModel

    for name, symmetric in (("distmult", True), ("complex", False)):
        torch.manual_seed(0)
        m = KgeModel(3, 1, KgeConfig(model=name, rank=4, init_scale=1.0), "cpu")
        s, _ = m.scores(torch.tensor([0, 1]), torch.tensor([0, 0]))
        assert torch.isclose(s[0, 1], s[1, 0]).item() is symmetric


def test_unknown_model_name_is_rejected() -> None:
    pytest.importorskip("torch")
    from supplygraph.kge.model import KgeConfig, KgeModel

    with pytest.raises(ValueError, match="unknown model"):
        KgeModel(2, 1, KgeConfig(model="transe"), "cpu")


def test_report_json_is_serializable() -> None:
    ds = toy([(1, 0, 2)], [(3, 0, 2)])
    report = {name: summarize_ranks(fn(ds, ds.test)) for name, fn in data.BASELINES.items()}
    assert json.loads(json.dumps(report)).keys() == data.BASELINES.keys()


def test_training_keeps_the_best_validation_epoch() -> None:
    pytest.importorskip("torch")
    from supplygraph.kge.model import KgeConfig, evaluate, train

    ds = split(_hub_graph(), valid_frac=0.1, test_frac=0.1, seed=2)
    # lr 0.5 overfits this graph after peaking, so the last epoch is not the best one
    model, history = train(ds, KgeConfig(model="complex", rank=16, epochs=60, batch_size=64,
                                         lr=0.5, reg=0.0, device="cpu"))
    best = max(row["valid_mrr"] for row in history)
    assert evaluate(model, ds, ds.valid)["mrr"] == pytest.approx(best, abs=1e-4)


def test_hybrid_puts_rule_candidates_first_and_falls_back_to_embeddings() -> None:
    torch = pytest.importorskip("torch")
    from supplygraph.kge.data import TwoHopRules
    from supplygraph.kge.model import KgeConfig, KgeModel, filtered_ranks

    # 0 = SUBFUND_OF, 1 = FUND-MANAGED_BY; sister sub-fund 2 is managed by 20.
    train = [(1, 0, 10), (2, 0, 10), (2, 1, 20)]
    ds = toy(train, [(1, 1, 20), (3, 1, 21)])
    model = KgeModel(len(ds.entities), len(ds.relations), KgeConfig(rank=4), "cpu")
    with torch.no_grad():  # embeddings that prefer 21 for every query
        model.ent.weight.zero_()
        model.rel.weight.zero_()
        model.ent.weight[:, 0] = 1.0
        model.rel.weight[:, 0] = 1.0
        model.ent.weight[21, 0] = 5.0
        model.ent.weight[20, 0] = 2.0  # breaks the tie with rule candidate 10 (copy)
    rules = TwoHopRules(ds.train)
    plain = filtered_ranks(model, ds, ds.test)
    hybrid = filtered_ranks(model, ds, ds.test, rules)
    assert plain[0] > 1 and hybrid[0] == 1.0   # rules propose 20 (and 10); embedding orders them
    assert plain[1] == hybrid[1] == 1.0        # no rule support: embeddings decide
