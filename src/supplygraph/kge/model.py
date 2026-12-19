"""Knowledge-graph embedding models trained on kge/data.py datasets (torch, `ml` extra).

ComplEx (Trouillon et al. 2016) and DistMult (Yang et al. 2015), trained the way Lacroix et al.
(2018) showed works best for them: every query (h, r, ?) is scored against *all* entities with
a softmax cross-entropy (1-N scoring), reciprocal relations (t, r^-1, ?) are added so heads are
learned too, and the N3 norm regularizes the embeddings. Scoring is a matrix product, so
filtered ranking over ~600k candidate entities runs on one laptop GPU.

DistMult scores <h, r, t>, which is symmetric in h and t: it cannot tell "A is consolidated by
B" from "B is consolidated by A". ComplEx uses complex embeddings and Re<h, r, conj(t)>, which
is not. That is the reason both are reported.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from supplygraph.kge.data import (
    Dataset,
    IdTriple,
    TwoHopRules,
    rank_from_counts,
    summarize_ranks,
)

log = logging.getLogger(__name__)

MODELS = ("complex", "distmult")


@dataclass
class KgeConfig:
    model: str = "complex"
    rank: int = 128  # embedding size (complex: real + imaginary parts of this many dims)
    epochs: int = 20
    batch_size: int = 256
    lr: float = 0.1
    reg: float = 5e-3  # N3 weight
    init_scale: float = 1e-3
    seed: int = 0
    device: str | None = None
    eval_batch: int = 128
    valid_sample: int = 2000  # valid queries scored after every epoch; the best epoch is kept


def _torch():
    import torch

    return torch


class KgeModel:
    """Entity and relation embeddings; relations are doubled for the reciprocals."""

    def __init__(self, n_entities: int, n_relations: int, cfg: KgeConfig, device: str) -> None:
        torch = _torch()
        if cfg.model not in MODELS:
            raise ValueError(f"unknown model {cfg.model!r}; use one of {MODELS}")
        self.cfg, self.device = cfg, device
        width = 2 * cfg.rank if cfg.model == "complex" else cfg.rank
        self.ent = torch.nn.Embedding(n_entities, width).to(device)
        self.rel = torch.nn.Embedding(2 * n_relations, width).to(device)
        with torch.no_grad():
            self.ent.weight.mul_(cfg.init_scale)
            self.rel.weight.mul_(cfg.init_scale)
        self.n_relations = n_relations

    def parameters(self):
        return [self.ent.weight, self.rel.weight]

    def query(self, h, r):
        """The vector q such that score(h, r, t) = <q, e_t> (real part for ComplEx), plus the
        factors for the N3 regularizer."""
        torch = _torch()
        eh, er = self.ent(h), self.rel(r)
        if self.cfg.model == "distmult":
            return eh * er, (eh, er)
        k = self.cfg.rank
        hr, hi = eh[:, :k], eh[:, k:]
        rr, ri = er[:, :k], er[:, k:]
        # Re(<h, r, conj(t)>) = <(hr*rr - hi*ri), tr> + <(hr*ri + hi*rr), ti>
        q = torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], dim=1)
        return q, (self.modulus(eh), self.modulus(er))

    def modulus(self, e):
        """|e| per dimension: the complex modulus for ComplEx, the absolute value otherwise."""
        torch = _torch()
        if self.cfg.model == "distmult":
            return e.abs()
        k = self.cfg.rank
        return torch.sqrt(e[:, :k] ** 2 + e[:, k:] ** 2)

    def scores(self, h, r):
        q, factors = self.query(h, r)
        return q @ self.ent.weight.t(), factors


def _reciprocal(triples: Sequence[IdTriple], n_relations: int) -> list[IdTriple]:
    return [*triples, *[(t, r + n_relations, h) for h, r, t in triples]]


def train(ds: Dataset, cfg: KgeConfig | None = None) -> tuple[KgeModel, list[dict]]:
    torch = _torch()
    cfg = cfg or KgeConfig()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = KgeModel(len(ds.entities), len(ds.relations), cfg, device)
    optim = torch.optim.Adagrad(model.parameters(), lr=cfg.lr)
    examples = torch.tensor(_reciprocal(ds.train, len(ds.relations)), dtype=torch.long)
    history = []
    valid = random.Random(cfg.seed).sample(ds.valid, min(cfg.valid_sample, len(ds.valid)))
    best_mrr, best_state = -1.0, None
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        perm = examples[torch.randperm(len(examples))]
        total, batches = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            batch = perm[i:i + cfg.batch_size].to(device)
            logits, factors = model.scores(batch[:, 0], batch[:, 1])
            loss = torch.nn.functional.cross_entropy(logits, batch[:, 2])
            factors = (*factors, model.modulus(model.ent(batch[:, 2])))
            n3 = sum(torch.sum(torch.abs(f) ** 3) for f in factors) / len(batch)
            optim.zero_grad(set_to_none=True)
            (loss + cfg.reg * n3).backward()
            optim.step()
            total += loss.item()
            batches += 1
        row = {"epoch": epoch, "loss": round(total / batches, 4)}
        if valid:
            row["valid_mrr"] = summarize_ranks(filtered_ranks(model, ds, valid))["mrr"]
            if row["valid_mrr"] > best_mrr:
                best_mrr = row["valid_mrr"]
                best_state = [p.detach().cpu().clone() for p in model.parameters()]
        row["seconds"] = round(time.time() - t0, 1)
        history.append(row)
        log.info("kge %s epoch %s: %s", cfg.model, epoch, row)
    if best_state is not None:  # early stopping on the valid sample, never on test
        with torch.no_grad():
            for p, saved in zip(model.parameters(), best_state, strict=True):
                p.copy_(saved.to(p.device))
    return model, history


# Rule support dominates the embedding score in the hybrid: logits stay far below this.
RULE_BOOST = 1e4


def filtered_ranks(model: KgeModel, ds: Dataset, queries: Sequence[IdTriple],
                   rules: TwoHopRules | None = None) -> list[float]:
    """Tail ranks, filtered against every known true tail of (h, r). With `rules`, the hybrid:
    rule-supported candidates first (by support), ordered within the same support by the
    embedding score; the embedding alone orders everything the rules do not propose."""
    torch = _torch()
    ranks: list[float] = []
    with torch.no_grad():
        for i in range(0, len(queries), model.cfg.eval_batch):
            chunk = queries[i:i + model.cfg.eval_batch]
            h = torch.tensor([q[0] for q in chunk], device=model.device)
            r = torch.tensor([q[1] for q in chunk], device=model.device)
            t = torch.tensor([q[2] for q in chunk], device=model.device)
            scores, _ = model.scores(h, r)
            if rules is not None:
                b_rows, b_cols, b_vals = [], [], []
                for j, (qh, qr, _) in enumerate(chunk):
                    for cand, n in rules.support(qh, qr).items():
                        b_rows.append(j)
                        b_cols.append(cand)
                        b_vals.append(RULE_BOOST * n)
                if b_rows:
                    scores[torch.tensor(b_rows, device=model.device),
                           torch.tensor(b_cols, device=model.device)] += torch.tensor(
                        b_vals, device=model.device, dtype=scores.dtype)
            target = scores.gather(1, t[:, None])
            rows, cols = [], []
            for j, (qh, qr, qt) in enumerate(chunk):
                for other in ds.known.get((qh, qr), ()):
                    if other != qt:
                        rows.append(j)
                        cols.append(other)
            if rows:
                scores[torch.tensor(rows, device=model.device),
                       torch.tensor(cols, device=model.device)] = float("-inf")
            higher = (scores > target).sum(1)
            ties = (scores == target).sum(1) - 1
            ranks += [rank_from_counts(int(a), int(b))
                      for a, b in zip(higher.tolist(), ties.tolist(), strict=True)]
    return ranks


def evaluate(model: KgeModel, ds: Dataset, queries: Sequence[IdTriple]) -> dict:
    return summarize_ranks(filtered_ranks(model, ds, queries))


def config_dict(cfg: KgeConfig) -> dict:
    return asdict(cfg)
