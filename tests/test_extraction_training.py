"""Trained supplier extractor, data side: training filers and the leakage guard, teacher
labels -> token labels -> spans, the Ollama teacher and its cache. No torch, no network."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from supplygraph import pipeline
from supplygraph.config import Settings
from supplygraph.extract.evaluate import load_eval_set
from supplygraph.extract.model import mentions_from_spans, teacher_gold
from supplygraph.extract.suppliers import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    FilerContext,
    PassageRelations,
    Relation,
    is_grounded,
)
from supplygraph.extract.teacher import (
    TEACHER,
    LabelCache,
    OllamaTeacher,
    TeacherExtractor,
    label_passages,
)
from supplygraph.extract.text import Passage
from supplygraph.extract.training import (
    IGNORE,
    LABEL_ID,
    LeakageError,
    Span,
    assert_disjoint,
    bio_labels,
    char_spans,
    decode,
    is_dev_filer,
    merge_windows,
    read_training_filers,
    supplier_names,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval" / "extraction"

NVIDIA = FilerContext("1045810", "NVIDIA Corporation", ("NVIDIA CORP",))
TEXT = ("We utilize foundries, such as Taiwan Semiconductor Manufacturing Company Limited, or "
        "TSMC, and Samsung Electronics Co., Ltd., or Samsung, to produce our semiconductor "
        "wafers. Our competitors include Intel Corporation. NVIDIA Corporation designs GPUs.")
PASSAGE = Passage("p1", NVIDIA.cik, TEXT, 0, 2)


def rel(name, relationship="SUPPLIER", alias=None, evidence=None):
    return Relation(name=name, alias=alias, relationship=relationship,
                    evidence=evidence or TEXT.split(". ")[0])


def word_offsets(text: str) -> list[tuple[int, int]]:
    """A whitespace tokenizer with SentencePiece-style offsets that include the leading space,
    the case the trimming in bio_labels/decode exists for."""
    offsets, pos = [], 0
    for word in text.split(" "):
        start = text.index(word, pos)
        offsets.append((max(0, start - 1) if offsets else start, start + len(word)))
        pos = start + len(word)
    return offsets


# --- training filers and leakage ------------------------------------------------------------

def test_read_training_filers(tmp_path) -> None:
    path = tmp_path / "f.csv"
    path.write_text("cik,ticker,name\n0000723125,MU,MICRON TECHNOLOGY INC\n", encoding="utf-8")
    [filer] = read_training_filers(path)
    assert (filer.cik, filer.name, filer.lei) == ("723125", "MICRON TECHNOLOGY INC", "")


@pytest.mark.parametrize("body", ["cik,ticker,name\nabc,MU,Micron\n",
                                  "cik,ticker,name\n1,A,Alpha\n01,B,Beta\n"])
def test_read_training_filers_rejects_bad_and_duplicate_rows(tmp_path, body) -> None:
    path = tmp_path / "f.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        read_training_filers(path)


def test_assert_disjoint_normalizes_leading_zeros() -> None:
    assert_disjoint(["723125"], ["1045810"])
    with pytest.raises(LeakageError, match="1045810"):
        assert_disjoint(["0001045810", "723125"], ["1045810"])


def test_committed_training_filers_are_disjoint_from_the_gold_set() -> None:
    filers = read_training_filers(ROOT / "seeds" / "training_filers.csv")
    _, items, gold = load_eval_set(EVAL_DIR)
    assert len(filers) >= 100
    assert_disjoint([f.cik for f in filers],
                    {c.cik for c, _ in items} | {g.filer_cik for g in gold})


def test_ingest_training_filings_refuses_gold_filers_before_any_download(tmp_path) -> None:
    csv_path = tmp_path / "f.csv"
    csv_path.write_text("cik,ticker,name\n1045810,NVDA,NVIDIA CORP\n", encoding="utf-8")
    settings = Settings(data_dir=tmp_path, neo4j_uri="", neo4j_user="", neo4j_password="",
                        opensanctions_url="", sec_user_agent=None)
    # No SEC_USER_AGENT: had the guard not fired first, this would be a SecConfigError.
    with pytest.raises(LeakageError):
        pipeline.ingest_training_filings(settings, csv_path, EVAL_DIR)


def test_dev_split_is_by_filer_stable_and_roughly_sized() -> None:
    ciks = [str(c) for c in range(1000, 3000)]
    dev = [c for c in ciks if is_dev_filer(c)]
    assert dev == [c for c in ciks if is_dev_filer(c)]
    assert is_dev_filer("0001000") == is_dev_filer("1000")
    assert 0.10 < len(dev) / len(ciks) < 0.20


# --- teacher labels -> spans -> token labels ------------------------------------------------

def test_char_spans_tag_names_aliases_and_other_orgs_but_not_the_filer() -> None:
    spans = char_spans(TEXT, [
        rel("Taiwan Semiconductor Manufacturing Company Limited", alias="TSMC"),
        rel("Samsung Electronics Co., Ltd.", alias="Samsung"),
        rel("Intel Corporation", "COMPETITOR"),
        rel("NVIDIA Corporation", "OTHER"),  # the teacher wrongly listed the filer
    ], NVIDIA.all_names)
    got = [(s.text(TEXT), s.label) for s in spans]
    assert got == [("Taiwan Semiconductor Manufacturing Company Limited", "SUPPLIER"),
                   ("TSMC", "SUPPLIER"), ("Samsung Electronics Co., Ltd.", "SUPPLIER"),
                   ("Samsung", "SUPPLIER"), ("Intel Corporation", "ORG")]


def test_char_spans_prefer_longer_spans_and_supplier_on_ties() -> None:
    text = "We buy from Samsung Electronics and compete with Samsung."
    spans = char_spans(text, [rel("Samsung", "COMPETITOR"), rel("Samsung Electronics"),
                              rel("Samsung")], ())
    assert [(s.text(text), s.label) for s in spans] == [("Samsung Electronics", "SUPPLIER"),
                                                        ("Samsung", "SUPPLIER")]


def test_char_spans_respect_word_boundaries_and_skip_paraphrases() -> None:
    text = "Intelligent systems; we buy chips from Intel."
    spans = char_spans(text, [rel("Intel"), rel("Advanced Micro Devices")], ())
    assert [s.text(text) for s in spans] == ["Intel"]


def test_generic_phrases_are_not_company_names() -> None:
    from supplygraph.extract.training import is_named_company

    assert is_named_company("Samsung Electronics Co., Ltd.") and is_named_company("3M Company")
    assert not is_named_company("third-party manufacturers")
    assert not is_named_company("our contract manufacturers")


def test_char_spans_skip_generic_supplier_phrases() -> None:
    text = "We rely on third-party manufacturers and on Amkor Technology for assembly."
    spans = char_spans(text, [rel("third-party manufacturers"), rel("Amkor Technology")], ())
    assert [s.text(text) for s in spans] == ["Amkor Technology"]


def test_supplier_names_drop_generic_phrases() -> None:
    text = "We depend on third-party companies for the supply of memory."
    start = text.index("third-party companies")
    spans = [Span(start, start + len("third-party companies"), "SUPPLIER", 0.99)]
    assert supplier_names(text, spans, (), {}) == []


def test_bio_labels_mark_spans_and_ignore_special_tokens_and_filer_segment() -> None:
    text = "We buy from Samsung Electronics Co. now"
    offsets = word_offsets(text)
    spans = [Span(12, 35, "SUPPLIER")]
    # [CLS] filer [SEP] passage-words [SEP]
    full_offsets = [(0, 0), (0, 6), (0, 0), *offsets, (0, 0)]
    seq_ids = [None, 0, None, *[1] * len(offsets), None]
    labels = bio_labels(text, full_offsets, seq_ids, spans)
    assert labels[:3] == [IGNORE, IGNORE, IGNORE] and labels[-1] == IGNORE
    b, i = LABEL_ID["B-SUPPLIER"], LABEL_ID["I-SUPPLIER"]
    assert labels[3:-1] == [0, 0, 0, b, i, i, 0]


def one_hot(label_ids, p: float = 1.0):
    """Label ids -> probability rows, with p on the label and the rest spread evenly."""
    rows = []
    for lab in label_ids:
        lab = 0 if lab == IGNORE else lab
        rows.append([p if i == lab else (1 - p) / 4 for i in range(5)])
    return rows


def test_decode_inverts_bio_labels_with_scores() -> None:
    text = "We buy from Samsung Electronics Co. and Intel Corporation"
    offsets = word_offsets(text)
    seq = [1] * len(offsets)
    spans = [Span(12, 35, "SUPPLIER"), Span(40, 57, "ORG")]
    rows = one_hot(bio_labels(text, offsets, seq, spans), 0.9)
    rows[3] = one_hot([LABEL_ID["B-SUPPLIER"]], 0.6)[0]
    out = decode(text, offsets, seq, rows)
    assert [(s.start, s.end, s.label) for s in out] == [(12, 35, "SUPPLIER"), (40, 57, "ORG")]
    p_sup = [0.6 + 0.1, 0.9 + 0.025, 0.9 + 0.025]  # B-SUPPLIER + I-SUPPLIER mass per token
    assert out[0].score == pytest.approx(sum(p_sup) / 3)


def test_decode_types_the_whole_span_when_tokens_disagree() -> None:
    """Regression: argmax decoding split "Samsung Electronics Co." into an ORG piece and a
    SUPPLIER piece when the model wavered, and neither piece matched the gold supplier."""
    text = "buy from Samsung Electronics Co. today"
    offsets = word_offsets(text)
    b_org, i_sup = LABEL_ID["B-ORG"], LABEL_ID["I-SUPPLIER"]
    rows = [one_hot([0])[0], one_hot([0])[0],
            [0.05, 0.40, 0.0, 0.55, 0.0],  # "Samsung": argmax B-ORG, but SUPPLIER-ish
            [0.05, 0.0, 0.80, 0.0, 0.15],  # "Electronics": I-SUPPLIER
            [0.05, 0.0, 0.70, 0.0, 0.25],  # "Co.": I-SUPPLIER
            one_hot([0])[0]]
    assert rows[2].index(max(rows[2])) == b_org and rows[3].index(max(rows[3])) == i_sup
    [span] = decode(text, offsets, [1] * len(offsets), rows)
    assert (span.text(text), span.label) == ("Samsung Electronics Co.", "SUPPLIER")
    assert span.score == pytest.approx((0.40 + 0.80 + 0.70) / 3)


def test_decode_starts_a_new_span_at_a_b_tag_and_ends_at_o() -> None:
    text = "buy Samsung Intel chips"
    offsets = word_offsets(text)
    rows = one_hot([0, LABEL_ID["B-SUPPLIER"], LABEL_ID["B-ORG"], 0])
    out = decode(text, offsets, [1] * 4, rows)
    assert [(s.text(text), s.label) for s in out] == [("Samsung", "SUPPLIER"), ("Intel", "ORG")]


def test_decode_lets_an_entity_start_with_an_i_tag() -> None:
    text = "buy Samsung chips"
    out = decode(text, word_offsets(text), [1, 1, 1],
                 one_hot([0, LABEL_ID["I-SUPPLIER"], 0]))
    assert [(s.text(text), s.label) for s in out] == [("Samsung", "SUPPLIER")]


def test_merge_windows_keeps_the_best_of_overlapping_predictions() -> None:
    merged = merge_windows([Span(0, 10, "SUPPLIER", 0.6), Span(0, 10, "ORG", 0.9),
                            Span(20, 25, "SUPPLIER", 0.7)])
    assert merged == [Span(0, 10, "ORG", 0.9), Span(20, 25, "SUPPLIER", 0.7)]


def test_supplier_names_are_grounded_canonical_and_thresholded() -> None:
    aliases = {"TSMC": "Taiwan Semiconductor Manufacturing Company Limited"}
    tsmc = TEXT.index("TSMC")
    filer = TEXT.rindex("NVIDIA Corporation")
    spans = [Span(tsmc, tsmc + 4, "SUPPLIER", 0.95),
             Span(TEXT.index("Samsung"), TEXT.index("Samsung") + 7, "SUPPLIER", 0.4),
             Span(TEXT.index("Intel"), TEXT.index("Intel") + 17, "ORG", 0.99),
             Span(filer, filer + 18, "SUPPLIER", 0.99)]
    got = supplier_names(TEXT, spans, NVIDIA.all_names, aliases, threshold=0.5)
    assert [(n, w) for n, w, _ in got] == [(aliases["TSMC"], "TSMC")]
    assert is_grounded(got[0][2], "TSMC", TEXT)


def test_model_mentions_and_teacher_gold_feed_the_common_scorer() -> None:
    tsmc = TEXT.index("TSMC")
    [m] = mentions_from_spans(NVIDIA, PASSAGE, [Span(tsmc, tsmc + 4, "SUPPLIER", 0.9)],
                              {}, 0.5, "m")
    assert (m.method, m.supplier_name, m.filer_cik) == ("MODEL", "TSMC", NVIDIA.cik)
    from supplygraph.extract.model import LabelledPassage

    gold = teacher_gold([LabelledPassage(NVIDIA, PASSAGE, PassageRelations(relations=[
        rel("Taiwan Semiconductor Manufacturing Company Limited", alias="TSMC"),
        rel("Intel Corporation", "COMPETITOR"), rel("third-party manufacturers")]))])
    assert [(g.supplier, g.aliases) for g in gold] == [
        ("Taiwan Semiconductor Manufacturing Company Limited", ("TSMC",))]


# --- Ollama teacher ------------------------------------------------------------------------

def ollama(handler) -> OllamaTeacher:
    return OllamaTeacher("qwen2.5:7b", client=httpx.Client(
        base_url="http://ollama", transport=httpx.MockTransport(handler)))


def answer(relations: list[Relation]) -> dict:
    content = PassageRelations(relations=relations).model_dump_json()
    return {"message": {"role": "assistant", "content": content}}


def test_teacher_sends_the_claude_prompt_schema_and_a_large_context() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=answer([rel("Samsung Electronics Co., Ltd.")]))

    parsed = ollama(handler).classify(PASSAGE, NVIDIA)
    assert parsed.relations[0].name == "Samsung Electronics Co., Ltd."
    assert seen["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert seen["format"] == PassageRelations.model_json_schema()
    assert seen["options"] == {"temperature": 0, "num_ctx": 8192}
    assert json.loads(seen["messages"][1]["content"]) == {"filer": NVIDIA.name,
                                                          "passage": TEXT}


@pytest.mark.parametrize("response", [
    httpx.Response(500, text="model crashed"),
    httpx.Response(200, json={"message": {"content": "{not json"}}),
    httpx.Response(200, json={"message": {"content": '{"relations": [{"name": "X"}]}'}}),
    httpx.Response(200, json={"error": "no message"}),
])
def test_teacher_failures_return_none(response) -> None:
    assert ollama(lambda request: response).classify(PASSAGE, NVIDIA) is None


def test_label_cache_resumes_and_ignores_other_prompt_versions(tmp_path) -> None:
    path = tmp_path / "labels.jsonl"
    cache = LabelCache(path)
    cache.put(PASSAGE, "qwen2.5:7b", PassageRelations(relations=[rel("Samsung")]))
    old = {"passage_id": "p2", "filer_cik": "1", "model": "qwen2.5:7b",
           "prompt_version": PROMPT_VERSION + "-old", "relations": {"relations": []}}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(old) + "\n")
    reloaded = LabelCache(path)
    assert reloaded.get("p1", "qwen2.5:7b").relations[0].name == "Samsung"
    assert reloaded.get("p1", "other-model") is None
    assert reloaded.get("p2", "qwen2.5:7b") is None


def test_label_passages_skips_cached_and_never_caches_failures(tmp_path) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=answer([]))

    cache = LabelCache(tmp_path / "labels.jsonl")
    teacher = ollama(handler)
    other = Passage("p2", NVIDIA.cik, "Other text.", 0, 0)
    assert label_passages(teacher, cache, [(NVIDIA, PASSAGE), (NVIDIA, other)]) == {
        "cached": 0, "labelled": 1, "failed": 1}
    assert cache.get("p1", teacher.model) is None  # the failure was not recorded as "none"
    assert label_passages(teacher, cache, [(NVIDIA, PASSAGE), (NVIDIA, other)]) == {
        "cached": 1, "labelled": 1, "failed": 0}


def test_teacher_extractor_keeps_only_grounded_suppliers(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=answer([
            rel("Samsung Electronics Co., Ltd.", alias="Samsung"),
            rel("Micron Technology, Inc.", evidence="We buy DRAM from Micron Technology, Inc."),
            rel("Intel Corporation", "COMPETITOR", evidence="Our competitors include Intel "
                                                            "Corporation"),
        ]))

    extractor = TeacherExtractor(ollama(handler), LabelCache(tmp_path / "l.jsonl"), {})
    mentions = extractor.extract(PASSAGE, NVIDIA)
    assert [(m.supplier_name, m.method) for m in mentions] == [
        ("Samsung Electronics Co., Ltd.", TEACHER)]
