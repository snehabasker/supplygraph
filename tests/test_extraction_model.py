"""Trained supplier extractor, torch side: a tiny randomly initialised model built locally (no
download), trained end to end on CPU. Skipped where the `ml` extra is not installed (CI)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from supplygraph.extract.model import (  # noqa: E402
    META_FILE,
    LabelledPassage,
    ModelExtractor,
    TrainConfig,
    load_token_classifier,
    train,
)
from supplygraph.extract.suppliers import (  # noqa: E402
    FilerContext,
    PassageRelations,
    Relation,
    is_grounded,
)
from supplygraph.extract.text import Passage  # noqa: E402

NVIDIA = FilerContext("1045810", "NVIDIA Corporation", ("NVIDIA CORP",))
TEXT = ("We utilize foundries, such as TSMC, to produce our wafers. "
        "Our competitors include Intel Corporation.")


@pytest.fixture
def fp16_checkpoint(tmp_path):
    """A tiny BERT saved in fp16: the dtype that broke mixed-precision training (transformers 5
    kept the checkpoint's fp16 weights and GradScaler refused to unscale fp16 gradients)."""
    words = sorted({w.strip(".,").lower() for w in (TEXT + " NVIDIA").split()} | set(".,"))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    path = tmp_path / "tiny"
    path.mkdir()
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(path / "vocab.txt"))
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=64,
                                     max_position_embeddings=128)
    torch.manual_seed(0)
    transformers.BertModel(config).half().save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def test_loading_an_fp16_checkpoint_gives_fp32_weights(fp16_checkpoint) -> None:
    model = load_token_classifier(fp16_checkpoint, "cpu", num_labels=5)
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_train_then_extract_end_to_end(fp16_checkpoint, tmp_path) -> None:
    passage = Passage("p1", NVIDIA.cik, TEXT, 0, 1)
    relations = PassageRelations(relations=[
        Relation(name="TSMC", relationship="SUPPLIER", evidence=TEXT.split(". ")[0]),
        Relation(name="Intel Corporation", relationship="COMPETITOR",
                 evidence="Our competitors include Intel Corporation."),
    ])
    items = [LabelledPassage(NVIDIA, passage, relations)] * 16
    out = tmp_path / "model"
    cfg = TrainConfig(base_model=str(fp16_checkpoint), max_length=64, stride=16, epochs=25,
                      batch_size=8, lr=3e-3, warmup_ratio=0.0, device="cpu")
    result = train(items, items[:1], {}, out, cfg)

    assert result.dev["recall"] == 1.0 and result.dev["precision"] == 1.0
    meta = json.loads((out / META_FILE).read_text(encoding="utf-8"))
    assert meta["threshold"] == result.threshold and meta["best_epoch"] == result.best_epoch

    extractor = ModelExtractor(out, device="cpu")
    mentions = extractor.extract(passage, NVIDIA)
    assert [(m.supplier_name, m.method) for m in mentions] == [("TSMC", "MODEL")]
    assert is_grounded(mentions[0].evidence, "TSMC", TEXT)


def test_train_refuses_an_empty_training_set(fp16_checkpoint, tmp_path) -> None:
    with pytest.raises(ValueError, match="No training windows"):
        train([], [], {}, tmp_path / "m", TrainConfig(base_model=str(fp16_checkpoint),
                                                     device="cpu"))


def test_train_rejects_an_unknown_mixed_precision_mode(fp16_checkpoint, tmp_path) -> None:
    passage = Passage("p1", NVIDIA.cik, TEXT, 0, 1)
    item = LabelledPassage(NVIDIA, passage, PassageRelations(relations=[
        Relation(name="TSMC", relationship="SUPPLIER", evidence=TEXT.split(". ")[0])]))
    with pytest.raises(ValueError, match="amp"):
        train([item], [], {}, tmp_path / "m", TrainConfig(base_model=str(fp16_checkpoint),
                                                         max_length=64, stride=16, amp="int8",
                                                         device="cpu"))
