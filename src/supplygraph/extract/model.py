"""The trained supplier extractor: a transformer token classifier (default DeBERTa-v3-small)
fine-tuned on teacher labels (extract/training.py, extract/teacher.py).

Input per window: [CLS] filer name [SEP] passage window [SEP]. The filer name is there so the
model can tell the filer's own name from other companies. Passages longer than the window are
split with overlap and the window predictions merged.

Model selection (epoch, SUPPLIER threshold) uses the dev filers' teacher labels only; the
hand-labelled gold set is the test set and is never looked at during training.

torch and transformers are imported lazily (optional extra `ml`), so the rest of the package
and CI do not need them.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from supplygraph.extract.evaluate import SUPPLIER as GOLD_SUPPLIER
from supplygraph.extract.evaluate import GoldRow, score
from supplygraph.extract.suppliers import FilerContext, Mention, PassageRelations
from supplygraph.extract.text import Passage
from supplygraph.extract.training import (
    IGNORE,
    LABELS,
    bio_labels,
    char_spans,
    decode,
    is_named_company,
    merge_windows,
    supplier_names,
)

log = logging.getLogger(__name__)

MODEL = "MODEL"
DEFAULT_BASE_MODEL = "microsoft/deberta-v3-small"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
META_FILE = "supplygraph_extractor.json"
# transformers 5 swaps layers for kernels downloaded from the Hub when the `kernels` package is
# installed; that makes training depend on the network and breaks with the GPU hidden.
NO_HUB_KERNELS = {"use_kernels": False}


@dataclass
class TrainConfig:
    base_model: str = DEFAULT_BASE_MODEL
    max_length: int = 384
    stride: int = 96
    epochs: int = 6
    batch_size: int = 16
    lr: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 13
    # Mixed precision on CUDA: bf16 (DeBERTa-v3 overflows in fp16), fp16, or none.
    amp: str = "bf16"
    # Loss weight of entity tokens (B-/I-SUPPLIER, B-/I-ORG) relative to O: ~97% of the
    # tokens in a passage are O, and an unweighted model learns to predict only O.
    entity_weight: float = 1.0
    device: str | None = None  # None = cuda if available


@dataclass
class LabelledPassage:
    filer: FilerContext
    passage: Passage
    relations: PassageRelations


@dataclass
class TrainResult:
    best_epoch: int
    threshold: float
    dev: dict
    history: list[dict] = field(default_factory=list)
    train_passages: int = 0
    dev_passages: int = 0
    train_windows: int = 0
    seconds: float = 0.0


def teacher_gold(items: Sequence[LabelledPassage]) -> list[GoldRow]:
    """Teacher SUPPLIER relations as gold rows, so dev scoring reuses evaluate.score."""
    rows: dict[tuple[str, str], GoldRow] = {}
    for item in items:
        for rel in item.relations.relations:
            if (rel.relationship != "SUPPLIER" or not rel.name.strip()
                    or not is_named_company(rel.name)):
                continue  # same definition as the training labels (training.char_spans)
            key = (item.filer.cik, rel.name.strip())
            aliases = tuple(a for a in (rel.alias,) if a)
            rows[key] = GoldRow(item.filer.cik, rel.name.strip(), aliases, GOLD_SUPPLIER, "")
    return list(rows.values())


def load_token_classifier(path, device: str, **kwargs):
    """fp32 weights whatever the checkpoint's dtype (mixed precision needs fp32 master
    weights; transformers 5 would otherwise keep an fp16 checkpoint in fp16), and no Hub
    kernels."""
    import torch
    from transformers import AutoModelForTokenClassification

    return AutoModelForTokenClassification.from_pretrained(
        path, dtype=torch.float32, **NO_HUB_KERNELS, **kwargs).to(device)


def _pick_device(requested: str | None) -> str:
    import torch

    return requested or ("cuda" if torch.cuda.is_available() else "cpu")


def _encode(tokenizer, filer_name: str, text: str, cfg: TrainConfig):
    return tokenizer(filer_name, text, truncation="only_second", max_length=cfg.max_length,
                     stride=cfg.stride, return_overflowing_tokens=True,
                     return_offsets_mapping=True)


def build_features(tokenizer, items: Sequence[LabelledPassage], cfg: TrainConfig) -> list[dict]:
    features = []
    for item in items:
        spans = char_spans(item.passage.text, item.relations.relations, item.filer.all_names)
        enc = _encode(tokenizer, item.filer.name, item.passage.text, cfg)
        for w in range(len(enc["input_ids"])):
            labels = bio_labels(item.passage.text, enc["offset_mapping"][w],
                                enc.sequence_ids(w), spans)
            if all(lab == IGNORE for lab in labels):
                continue
            features.append({"input_ids": enc["input_ids"][w],
                             "attention_mask": enc["attention_mask"][w], "labels": labels})
    return features


def _collate(batch: list[dict], pad_id: int):
    import torch

    width = max(len(f["input_ids"]) for f in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in batch:
        pad = width - len(f["input_ids"])
        out["input_ids"].append(f["input_ids"] + [pad_id] * pad)
        out["attention_mask"].append(f["attention_mask"] + [0] * pad)
        out["labels"].append(f["labels"] + [IGNORE] * pad)
    return {k: torch.tensor(v) for k, v in out.items()}


class Predictor:
    """Runs a token classifier over passages and returns character spans."""

    def __init__(self, model, tokenizer, cfg: TrainConfig, device: str) -> None:
        self.model, self.tokenizer, self.cfg, self.device = model, tokenizer, cfg, device

    def spans(self, filer: FilerContext, passage: Passage):
        import torch

        enc = _encode(self.tokenizer, filer.name, passage.text, self.cfg)
        found = []
        self.model.eval()
        with torch.no_grad():
            for w in range(len(enc["input_ids"])):
                ids = torch.tensor([enc["input_ids"][w]], device=self.device)
                mask = torch.tensor([enc["attention_mask"][w]], device=self.device)
                probs = self.model(input_ids=ids, attention_mask=mask).logits[0].float()
                probs = probs.softmax(-1)
                found += decode(passage.text, enc["offset_mapping"][w], enc.sequence_ids(w),
                                probs.tolist())
        return merge_windows(found)


def mentions_from_spans(filer: FilerContext, passage: Passage, spans,
                        aliases: Mapping[str, str], threshold: float,
                        model_name: str | None) -> list[Mention]:
    return [Mention(passage.filer_cik, passage.id, name, written, None, evidence, MODEL,
                    model_name)
            for name, written, evidence in supplier_names(
                passage.text, spans, filer.all_names, aliases, threshold)]


def _dev_scores(predicted: list[tuple[LabelledPassage, list]], gold: list[GoldRow],
                aliases: Mapping[str, str]) -> dict[float, dict]:
    out = {}
    for t in THRESHOLDS:
        mentions = [m for item, spans in predicted
                    for m in mentions_from_spans(item.filer, item.passage, spans, aliases, t,
                                                 None)]
        report = score(mentions, gold)
        out[t] = {k: report[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")}
    return out


def train(train_items: Sequence[LabelledPassage], dev_items: Sequence[LabelledPassage],
          aliases: Mapping[str, str], out_dir: Path, cfg: TrainConfig | None = None,
          log_metric: Callable[[str, float, int], None] | None = None) -> TrainResult:
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    cfg = cfg or TrainConfig()
    if cfg.amp not in ("bf16", "fp16", "none"):
        raise ValueError(f"amp must be bf16, fp16 or none, not {cfg.amp!r}")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = _pick_device(cfg.device)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = load_token_classifier(
        cfg.base_model, device, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={n: i for i, n in enumerate(LABELS)})
    features = build_features(tokenizer, train_items, cfg)
    if not features:
        raise ValueError("No training windows: are there teacher labels for the train filers?")
    steps_per_epoch = math.ceil(len(features) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, int(cfg.warmup_ratio * total), total)
    use_amp = cfg.amp != "none" and device == "cuda"
    amp_dtype = torch.bfloat16 if cfg.amp == "bf16" else torch.float16
    # Loss scaling is only needed for fp16's narrow exponent range.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and cfg.amp == "fp16")
    class_weights = torch.tensor([1.0] + [cfg.entity_weight] * (len(LABELS) - 1),
                                 device=device)
    gold = teacher_gold(dev_items)
    predictor = Predictor(model, tokenizer, cfg, device)

    result = TrainResult(best_epoch=-1, threshold=0.5, dev={}, train_passages=len(train_items),
                         dev_passages=len(dev_items), train_windows=len(features))
    best_f1 = -1.0
    step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        random.shuffle(features)
        running = 0.0
        for i in range(0, len(features), cfg.batch_size):
            batch = {k: v.to(device) for k, v in
                     _collate(features[i:i + cfg.batch_size], tokenizer.pad_token_id).items()}
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().view(-1, len(LABELS)), batch["labels"].view(-1),
                weight=class_weights, ignore_index=IGNORE)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()
            step += 1
        train_loss = running / steps_per_epoch
        predicted = [(item, predictor.spans(item.filer, item.passage)) for item in dev_items]
        scores = _dev_scores(predicted, gold, aliases)
        t_best = max(scores, key=lambda t: (scores[t]["f1"], t))
        row = {"epoch": epoch, "train_loss": round(train_loss, 4), "threshold": t_best,
               **scores[t_best]}
        result.history.append(row)
        log.info("epoch %s: %s", epoch, row)
        if log_metric:
            log_metric("train_loss", train_loss, epoch)
            log_metric("dev_f1", scores[t_best]["f1"], epoch)
        if scores[t_best]["f1"] > best_f1:
            best_f1 = scores[t_best]["f1"]
            result.best_epoch, result.threshold, result.dev = epoch, t_best, scores[t_best]
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    result.seconds = round(time.time() - t0, 1)
    meta = {"base_model": cfg.base_model, "max_length": cfg.max_length, "stride": cfg.stride,
            "threshold": result.threshold, "best_epoch": result.best_epoch, "dev": result.dev,
            "history": result.history, "train_passages": result.train_passages,
            "dev_passages": result.dev_passages, "train_windows": result.train_windows,
            "seed": cfg.seed, "seconds": result.seconds, "epochs": cfg.epochs, "lr": cfg.lr,
            "batch_size": cfg.batch_size, "entity_weight": cfg.entity_weight, "amp": cfg.amp}
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return result


class ModelExtractor:
    """The trained extractor behind the common Extractor interface."""

    method = MODEL

    def __init__(self, model_dir: Path, aliases: Mapping[str, str] | None = None,
                 threshold: float | None = None, device: str | None = None) -> None:
        from transformers import AutoTokenizer

        meta = json.loads((model_dir / META_FILE).read_text(encoding="utf-8"))
        self.meta = meta
        self.model = f"{meta['base_model']}+teacher"
        self.threshold = meta["threshold"] if threshold is None else threshold
        self.aliases = dict(aliases or {})
        device = _pick_device(device)
        cfg = TrainConfig(base_model=meta["base_model"], max_length=meta["max_length"],
                          stride=meta["stride"])
        net = load_token_classifier(model_dir, device)
        self._predictor = Predictor(net, AutoTokenizer.from_pretrained(model_dir), cfg, device)

    def extract(self, passage: Passage, filer: FilerContext) -> list[Mention]:
        spans = self._predictor.spans(filer, passage)
        return mentions_from_spans(filer, passage, spans, self.aliases, self.threshold,
                                   self.model)
