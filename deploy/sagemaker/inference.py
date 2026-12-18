"""SageMaker inference handler for the ER review gate (the scikit-learn framework container).

The container loads this file from `code/` in the model archive and calls the four functions
below. `learned.py` sits next to it in `code/`: it is `supplygraph/er/learned.py`, copied
verbatim by `supplygraph sagemaker-package`, so the endpoint scores exactly like `resolve`.

Request:  {"instances": [{"score": .., "name_score": .., "country_relation": "match",
                          "name_tokens": 3, "generic": false,
                          "left_name": "..", "right_name": ".."}, ...]}
Response: {"probabilities": [..], "threshold": 0.52, "model_format": "..."}
"""

from __future__ import annotations

import json
import os

from learned import MODEL_FORMAT, ReviewModel

MAX_INSTANCES = 1000
JSON = "application/json"


def model_fn(model_dir: str) -> ReviewModel:
    return ReviewModel.load(os.path.join(model_dir, "model.json"))


def input_fn(body: bytes | str, content_type: str = JSON) -> list[dict]:
    if not content_type.startswith(JSON):
        raise ValueError(f"unsupported content type {content_type!r}; send {JSON}")
    payload = json.loads(body)
    instances = payload.get("instances") if isinstance(payload, dict) else None
    if not isinstance(instances, list):
        raise ValueError('expected {"instances": [...]}')
    if len(instances) > MAX_INSTANCES:
        raise ValueError(f"at most {MAX_INSTANCES} instances per request")
    return instances


def predict_fn(instances: list[dict], model: ReviewModel) -> dict:
    probabilities, threshold = model.score(instances)
    return {"probabilities": probabilities, "threshold": threshold,
            "model_format": MODEL_FORMAT}


def output_fn(prediction: dict, accept: str = JSON) -> tuple[str, str]:
    if accept not in (JSON, "*/*"):
        raise ValueError(f"unsupported accept type {accept!r}; use {JSON}")
    return json.dumps(prediction), JSON
