"""The learned ER review gate: model file, SageMaker client, model archive and its handler.

No network: the SageMaker runtime client is a real boto3 client under botocore's `Stubber`,
and the inference handler runs from an extracted model archive, as the container would.
"""

from __future__ import annotations

import ast
import importlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from typer.testing import CliRunner

from supplygraph import cli
from supplygraph.er import learned
from supplygraph.er.evaluate import choose_gate_threshold
from supplygraph.er.review_gate import (
    INFERENCE_HANDLER,
    GateError,
    SageMakerReviewScorer,
    gate_scores,
    load_gate,
    model_path,
    package,
)

MODEL = learned.ReviewModel(weights=(4.0, 5.0, 1.0, -0.5, -0.2, 0.4, 0.9), bias=-10.0,
                            threshold=0.6, trained_on={"split": "dev"})


def row(score=0.93, name_score=0.93, country="match", tokens=3, generic=False,
        left="Kama Trading House", right="Kama Trading House Volga") -> dict:
    return {"score": score, "name_score": name_score, "country_relation": country,
            "name_tokens": tokens, "generic": generic, "left_name": left, "right_name": right}


# --- the model file ------------------------------------------------------------------------

def test_learned_module_is_stdlib_only_so_it_can_ship_in_the_model_archive() -> None:
    tree = ast.parse(Path(learned.__file__).read_text(encoding="utf-8"))
    imported = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
                for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported


@pytest.mark.parametrize("path", [learned.__file__, str(INFERENCE_HANDLER)])
def test_container_code_parses_as_python_3_9(path) -> None:
    """The scikit-learn 1.2-1 container runs Python 3.9 (deploy/aws: sklearn_image_tag)."""
    source = Path(path).read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 9))
    assert "strict=" not in source  # zip(strict=) is 3.10+ and only fails at runtime


def test_features_encode_country_and_name_shape() -> None:
    f = dict(zip(learned.FEATURES, learned.features(row(country="mismatch", tokens=9,
                                                        generic=True, left="ab",
                                                        right="abcd")), strict=True))
    assert f["country_match"] == 0.0 and f["country_mismatch"] == 1.0
    assert f["name_tokens"] == 1.0  # capped at 5 tokens
    assert f["generic"] == 1.0 and f["length_ratio"] == 0.5


def test_a_row_missing_a_field_is_rejected() -> None:
    bad = row()
    del bad["country_relation"]
    with pytest.raises(ValueError, match="country_relation"):
        learned.features(bad)


def test_model_round_trips_and_scores_like_before(tmp_path) -> None:
    path = tmp_path / "m.json"
    MODEL.save(path)
    loaded = learned.ReviewModel.load(path)
    assert loaded == MODEL
    probs, threshold = loaded.score([row(), row(score=0.5, name_score=0.5)])
    assert threshold == 0.6 and probs[0] > probs[1] and all(0 < p < 1 for p in probs)


@pytest.mark.parametrize(("change", "match"), [
    ({"format": "something-else"}, "not a review-gate model"),
    ({"features": ["score"]}, "different features"),
    ({"weights": [1.0]}, "expected 7 weights"),
    ({"threshold": 1.5}, "outside"),
])
def test_incompatible_model_files_are_refused(change, match) -> None:
    with pytest.raises(ValueError, match=match):
        learned.ReviewModel.from_dict({**MODEL.to_dict(), **change})


def test_sigmoid_is_stable_for_extreme_inputs() -> None:
    huge = learned.ReviewModel(weights=(1e4,) + (0.0,) * 6, bias=0.0, threshold=0.5)
    assert huge.probability(row(score=1.0)) == 1.0
    assert huge.probability(row(score=-1.0)) == 0.0


# --- threshold choice (dev only) -----------------------------------------------------------

def test_gate_threshold_keeps_the_required_share_of_true_matches() -> None:
    probs = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    truth = [True, True, True, True, False, False]
    assert choose_gate_threshold(probs, truth, min_recall=1.0) == 0.3
    assert choose_gate_threshold(probs, truth, min_recall=0.75) == 0.7


def test_gate_threshold_is_zero_when_dev_has_no_true_match_to_protect() -> None:
    assert choose_gate_threshold([0.9, 0.1], [False, False]) == 0.0


# --- the SageMaker client ------------------------------------------------------------------

def stubbed_runtime():
    client = boto3.client("sagemaker-runtime", region_name="eu-west-1",
                          aws_access_key_id="x", aws_secret_access_key="y")
    return client, Stubber(client)


def body(payload) -> StreamingBody:
    raw = json.dumps(payload).encode()
    return StreamingBody(io.BytesIO(raw), len(raw))


def test_sagemaker_scorer_batches_and_reads_the_endpoint_threshold() -> None:
    client, stub = stubbed_runtime()
    rows = [row(left=f"c{i}") for i in range(3)]
    for chunk, probs in ((rows[:2], [0.9, 0.1]), (rows[2:], [0.5])):
        stub.add_response(
            "invoke_endpoint",
            {"Body": body({"probabilities": probs, "threshold": 0.66}),
             "ContentType": "application/json"},
            {"EndpointName": "supplygraph-er-review", "ContentType": "application/json",
             "Accept": "application/json", "Body": json.dumps({"instances": chunk})})
    with stub:
        probs, threshold = SageMakerReviewScorer("supplygraph-er-review", client=client,
                                                 batch=2).score(rows)
    assert probs == [0.9, 0.1, 0.5] and threshold == 0.66
    stub.assert_no_pending_responses()


@pytest.mark.parametrize("payload", [
    {"probabilities": [0.5, 0.5], "threshold": 0.5},  # wrong length
    {"probabilities": [1.7], "threshold": 0.5},  # not a probability
    {"threshold": 0.5},  # missing
    ["not", "a", "dict"],
])
def test_sagemaker_scorer_rejects_malformed_responses(payload) -> None:
    client, stub = stubbed_runtime()
    stub.add_response("invoke_endpoint", {"Body": body(payload)})
    with stub, pytest.raises(GateError):
        SageMakerReviewScorer("ep", client=client).score([row()])


def test_sagemaker_errors_become_gate_errors_and_queue_everything() -> None:
    client, stub = stubbed_runtime()
    stub.add_client_error("invoke_endpoint", service_error_code="ModelError",
                          http_status_code=424)
    cand = SimpleNamespace(left_id="L", right_id="S", **{
        k: v for k, v in row().items()})
    with stub:
        assert gate_scores(SageMakerReviewScorer("ep", client=client), [cand]) is None


# --- choosing the gate ---------------------------------------------------------------------

def test_load_gate_choices(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("SUPPLYGRAPH_REVIEW_GATE", raising=False)
    monkeypatch.delenv("SUPPLYGRAPH_SAGEMAKER_ENDPOINT", raising=False)
    assert load_gate(None, tmp_path) is None and load_gate("off", tmp_path) is None
    with pytest.raises(ValueError, match="train-review-model"):
        load_gate("local", tmp_path)
    MODEL.save(model_path(tmp_path))
    assert load_gate("local", tmp_path) == MODEL
    with pytest.raises(ValueError, match="SUPPLYGRAPH_SAGEMAKER_ENDPOINT"):
        load_gate("sagemaker", tmp_path)
    monkeypatch.setenv("SUPPLYGRAPH_REVIEW_GATE", "lambda")
    with pytest.raises(ValueError, match="expected one of"):
        load_gate(None, tmp_path)


def test_sagemaker_gate_from_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SUPPLYGRAPH_REVIEW_GATE", "sagemaker")
    monkeypatch.setenv("SUPPLYGRAPH_SAGEMAKER_ENDPOINT", "supplygraph-er-review")
    monkeypatch.setenv("AWS_REGION", "eu-west-3")
    gate = load_gate(None, tmp_path)
    assert isinstance(gate, SageMakerReviewScorer) and gate.endpoint == "supplygraph-er-review"
    assert gate.client.meta.region_name == "eu-west-3"


def test_cli_resolve_rejects_a_misconfigured_gate(raw_data_dir, monkeypatch) -> None:
    from supplygraph import pipeline
    from supplygraph.config import load_settings

    monkeypatch.setenv("SUPPLYGRAPH_DATA_DIR", str(raw_data_dir))
    pipeline.build(load_settings())
    out = CliRunner().invoke(cli.app, ["resolve", "--review-gate", "local"])
    assert out.exit_code == 2 and "train-review-model" in out.output


# --- the model archive and its handler -----------------------------------------------------

def test_model_archive_is_deterministic_and_complete(tmp_path) -> None:
    MODEL.save(tmp_path / "model.json")
    a = package(tmp_path / "model.json", tmp_path / "a.tar.gz").read_bytes()
    b = package(tmp_path / "model.json", tmp_path / "b.tar.gz").read_bytes()
    assert a == b  # same model + code -> same bytes -> no needless endpoint redeploy
    with tarfile.open(tmp_path / "a.tar.gz") as tar:
        assert sorted(tar.getnames()) == ["code/inference.py", "code/learned.py", "model.json"]


def test_packaging_refuses_a_broken_model(tmp_path) -> None:
    (tmp_path / "model.json").write_text('{"format": "nope"}', encoding="utf-8")
    with pytest.raises(ValueError):
        package(tmp_path / "model.json", tmp_path / "m.tar.gz")


@pytest.fixture
def handler(tmp_path, monkeypatch):
    """The packaged inference.py, imported from an extracted archive like the container does."""
    MODEL.save(tmp_path / "src.json")
    package(tmp_path / "src.json", tmp_path / "model.tar.gz")
    model_dir = tmp_path / "opt_ml_model"
    with tarfile.open(tmp_path / "model.tar.gz") as tar:
        tar.extractall(model_dir, filter="data")
    monkeypatch.syspath_prepend(str(model_dir / "code"))
    for name in ("inference", "learned"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("inference")
    yield module, module.model_fn(str(model_dir))
    for name in ("inference", "learned"):
        sys.modules.pop(name, None)


def test_packaged_handler_scores_exactly_like_resolve(handler) -> None:
    module, model = handler
    rows = [row(), row(score=0.91, country="mismatch")]
    data = module.input_fn(json.dumps({"instances": rows}), "application/json")
    body_out, content_type = module.output_fn(module.predict_fn(data, model), "application/json")
    out = json.loads(body_out)
    assert content_type == "application/json"
    assert out["probabilities"] == MODEL.score(rows)[0] and out["threshold"] == 0.6


@pytest.mark.parametrize(("payload", "content_type", "match"), [
    ('{"instances": []}', "text/csv", "unsupported content type"),
    ('{"rows": []}', "application/json", "expected"),
    (json.dumps({"instances": [{}] * 1001}), "application/json", "at most"),
])
def test_packaged_handler_rejects_bad_requests(handler, payload, content_type, match) -> None:
    module, _ = handler
    with pytest.raises(ValueError, match=match):
        module.input_fn(payload, content_type)
