"""Learned review gate for entity resolution: which borderline candidates are worth a review.

The rule matcher's auto-match band is kept as is (a learned score did not beat it on test).
What the learned model improves is the *review band*: candidates scored 0.90-0.97 go to
Claude or an analyst, and on the test split most of them are not matches. A logistic
regression over the candidate's own features (scores, country relation, name shape - never
identifiers) puts a probability on each, and candidates below a dev-chosen threshold are
recorded as `REVIEW_GATE` no-matches instead of queued (docs/entity-resolution.md).

**Stdlib only, no supplygraph imports, Python 3.9 syntax.** This file is copied verbatim into
the SageMaker model archive (`supplygraph sagemaker-package`), so the endpoint and `resolve`
score with the same code; tests enforce both rules. Training (scikit-learn) lives in
`er/evaluate.py`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODEL_FORMAT = "supplygraph.er.review-gate/1"
FEATURES = ("score", "name_score", "country_match", "country_mismatch", "name_tokens",
            "generic", "length_ratio")
ROW_FIELDS = ("score", "name_score", "country_relation", "name_tokens", "generic",
              "left_name", "right_name")


def candidate_row(candidate: Any) -> dict:
    """The JSON-safe fields the model reads, from a `matcher.Candidate` (duck-typed)."""
    return {
        "score": float(candidate.score),
        "name_score": float(candidate.name_score),
        "country_relation": str(candidate.country_relation),
        "name_tokens": int(candidate.name_tokens),
        "generic": bool(candidate.generic),
        "left_name": str(candidate.left_name),
        "right_name": str(candidate.right_name),
    }


def features(row: Mapping[str, Any]) -> list[float]:
    missing = [f for f in ROW_FIELDS if f not in row]
    if missing:
        raise ValueError(f"candidate row lacks {missing}")
    left, right = str(row["left_name"]), str(row["right_name"])
    longest = max(len(left), len(right), 1)
    return [
        float(row["score"]),
        float(row["name_score"]),
        1.0 if row["country_relation"] == "match" else 0.0,
        1.0 if row["country_relation"] == "mismatch" else 0.0,
        min(int(row["name_tokens"]), 5) / 5,
        1.0 if row["generic"] else 0.0,
        min(len(left), len(right)) / longest,
    ]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class ReviewModel:
    weights: tuple[float, ...]
    bias: float
    threshold: float  # chosen on dev: below it, a review-band candidate is not queued
    trained_on: dict = field(default_factory=dict)  # split, sizes, eval-set fingerprint

    def __post_init__(self) -> None:
        if len(self.weights) != len(FEATURES):
            raise ValueError(f"expected {len(FEATURES)} weights, got {len(self.weights)}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold {self.threshold} outside [0, 1]")

    def probability(self, row: Mapping[str, Any]) -> float:
        # Lengths agree by construction (__post_init__, features()); 3.9 has no strict zip.
        z = self.bias + sum(w * x for w, x in zip(self.weights, features(row)))
        return _sigmoid(z)

    def score(self, rows: Iterable[Mapping[str, Any]]) -> tuple[list[float], float]:
        """(probabilities, threshold) - the same shape the SageMaker endpoint returns."""
        return [self.probability(r) for r in rows], self.threshold

    def to_dict(self) -> dict:
        return {"format": MODEL_FORMAT, "features": list(FEATURES),
                "weights": list(self.weights), "bias": self.bias,
                "threshold": self.threshold, "trained_on": self.trained_on}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReviewModel:
        if data.get("format") != MODEL_FORMAT:
            raise ValueError(f"not a review-gate model (format={data.get('format')!r})")
        if tuple(data.get("features") or ()) != FEATURES:
            raise ValueError("model was trained on different features; retrain it")
        return cls(tuple(float(w) for w in data["weights"]), float(data["bias"]),
                   float(data["threshold"]), dict(data.get("trained_on") or {}))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReviewModel:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
