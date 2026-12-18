"""Where the review gate's scores come from: a local model file or a SageMaker endpoint.

`SUPPLYGRAPH_REVIEW_GATE` (or `resolve --review-gate`) picks it:

* `off` (default) - the rule review band, unchanged;
* `local` - `data/models/er_review_model.json` (`supplygraph train-review-model`);
* `sagemaker` - the serverless endpoint `SUPPLYGRAPH_SAGEMAKER_ENDPOINT` in AWS_REGION, which
  serves the same model (`deploy/aws`, docs/aws.md).

A gate only ever *removes* candidates from the rule review band, and any scoring failure
(endpoint down, throttled, bad response) leaves the whole band queued: failures go to review,
never to a silent decision.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
import os
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from supplygraph.er import learned

log = logging.getLogger(__name__)

OFF, LOCAL, SAGEMAKER = "off", "local", "sagemaker"
GATES = (OFF, LOCAL, SAGEMAKER)
BATCH = 200  # instances per InvokeEndpoint call (the handler accepts up to 1000)
INFERENCE_HANDLER = Path(__file__).resolve().parents[3] / "deploy" / "sagemaker" / "inference.py"


class ReviewScorer(Protocol):
    def score(self, rows: Sequence[dict]) -> tuple[list[float], float]:
        """(probability per row, threshold below which a row is not queued)."""
        ...


class GateError(RuntimeError):
    """Scoring failed; the caller keeps the full rule review band."""


class SageMakerReviewScorer:
    def __init__(self, endpoint: str, region: str | None = None, client: Any | None = None,
                 batch: int = BATCH) -> None:
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "sagemaker-runtime", region_name=region,
                # Serverless endpoints cold-start in seconds; don't let one stall `resolve`.
                config=Config(connect_timeout=5, read_timeout=60,
                              retries={"max_attempts": 3, "mode": "adaptive"}))
        self.endpoint = endpoint
        self.client = client
        self.batch = batch

    def score(self, rows: Sequence[dict]) -> tuple[list[float], float]:
        from botocore.exceptions import BotoCoreError, ClientError

        probabilities: list[float] = []
        threshold: float | None = None
        for start in range(0, len(rows), self.batch):
            chunk = list(rows[start:start + self.batch])
            try:
                response = self.client.invoke_endpoint(
                    EndpointName=self.endpoint, ContentType="application/json",
                    Accept="application/json", Body=json.dumps({"instances": chunk}))
                body = json.loads(response["Body"].read())
            except (BotoCoreError, ClientError, ValueError, KeyError) as exc:
                raise GateError(f"SageMaker endpoint {self.endpoint}: {exc}") from exc
            probs = body.get("probabilities") if isinstance(body, dict) else None
            if not isinstance(probs, list) or len(probs) != len(chunk):
                raise GateError(f"SageMaker endpoint {self.endpoint}: malformed response")
            if not all(isinstance(p, (int, float)) and 0.0 <= p <= 1.0 for p in probs):
                raise GateError(f"SageMaker endpoint {self.endpoint}: probability out of range")
            threshold = float(body["threshold"])
            probabilities += [float(p) for p in probs]
        return probabilities, threshold if threshold is not None else 1.0


def model_path(data_dir: Path) -> Path:
    return data_dir / "models" / "er_review_model.json"


def load_gate(kind: str | None, data_dir: Path) -> ReviewScorer | None:
    kind = (kind or os.getenv("SUPPLYGRAPH_REVIEW_GATE") or OFF).strip().lower()
    if kind not in GATES:
        raise ValueError(f"review gate {kind!r}: expected one of {GATES}")
    if kind == OFF:
        return None
    if kind == LOCAL:
        path = model_path(data_dir)
        if not path.exists():
            raise ValueError(f"no review model at {path}; run `supplygraph train-review-model`")
        return learned.ReviewModel.load(path)
    endpoint = os.getenv("SUPPLYGRAPH_SAGEMAKER_ENDPOINT")
    if not endpoint:
        raise ValueError("review gate 'sagemaker' needs SUPPLYGRAPH_SAGEMAKER_ENDPOINT")
    return SageMakerReviewScorer(endpoint, os.getenv("AWS_REGION")
                                 or os.getenv("AWS_DEFAULT_REGION"))


def gate_scores(scorer: ReviewScorer | None, candidates: Sequence[Any]
                ) -> tuple[dict[tuple[str, str], float], float] | None:
    """(left_id, right_id) -> probability, plus the threshold; None when there is no gate or
    scoring failed (then every review-band candidate stays queued)."""
    if scorer is None or not candidates:
        return None
    try:
        probs, threshold = scorer.score([learned.candidate_row(c) for c in candidates])
    except GateError as exc:
        log.warning("Review gate unavailable (%s); queueing the whole review band", exc)
        return None
    return {(c.left_id, c.right_id): p for c, p in zip(candidates, probs, strict=True)}, threshold


def package(model_file: Path, out: Path) -> Path:
    """model.tar.gz for SageMaker: model.json + code/inference.py + code/learned.py.

    Deterministic (fixed mtimes, sorted entries), so the archive's hash - and with it the
    Terraform S3 object - only changes when the model or the code does."""
    learned.ReviewModel.load(model_file)  # refuse to package something that won't load
    entries = {
        "model.json": model_file.read_bytes(),
        "code/inference.py": INFERENCE_HANDLER.read_bytes(),
        "code/learned.py": Path(learned.__file__).read_bytes(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    # gzip's own header carries a timestamp too: pin it, or every archive differs.
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(entries):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(entries[name]), 0, 0o644
            tar.addfile(info, io.BytesIO(entries[name]))
    out.write_bytes(buf.getvalue())
    return out
