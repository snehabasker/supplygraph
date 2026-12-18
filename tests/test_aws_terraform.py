"""Invariants of deploy/aws (read as text: no AWS calls, no terraform binary needed).

`terraform validate` checks the syntax; these check the decisions a careless edit could undo.
"""

from __future__ import annotations

import re
from pathlib import Path

from supplygraph.er.review_gate import INFERENCE_HANDLER

AWS = Path(__file__).resolve().parents[1] / "deploy" / "aws"
MAIN = (AWS / "main.tf").read_text(encoding="utf-8")
OUTPUTS = (AWS / "outputs.tf").read_text(encoding="utf-8")


def block(kind: str, name: str) -> str:
    """The body of `resource|data "<kind>" "<name>" { ... }` (brace-matched)."""
    m = re.search(rf'(resource|data) "{kind}" "{name}" \{{', MAIN)
    assert m, f"{kind}.{name} missing"
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(MAIN[i], 0)
        i += 1
    return MAIN[m.end():i - 1]


def test_endpoint_is_serverless_so_it_costs_nothing_idle() -> None:
    config = block("aws_sagemaker_endpoint_configuration", "review")
    assert "serverless_config" in config
    assert "instance_type" not in config and "initial_instance_count" not in config


def test_model_bucket_is_private_and_encrypted() -> None:
    access = block("aws_s3_bucket_public_access_block", "models")
    for flag in ("block_public_acls", "block_public_policy", "ignore_public_acls",
                 "restrict_public_buckets"):
        assert re.search(rf"{flag}\s*=\s*true", access), flag
    assert "BucketOwnerEnforced" in block("aws_s3_bucket_ownership_controls", "models")
    assert "sse_algorithm" in block("aws_s3_bucket_server_side_encryption_configuration",
                                    "models")


def test_app_may_invoke_only_this_endpoint() -> None:
    app = block("aws_iam_policy_document", "app")
    assert "resources = [aws_sagemaker_endpoint.review.arn]" in app
    assert '"sagemaker:*"' not in MAIN and '"s3:*"' not in MAIN and '"bedrock-mantle:*"' not in MAIN


def test_endpoint_role_reads_only_the_model_prefix() -> None:
    role = block("aws_iam_policy_document", "sagemaker")
    assert '"${aws_s3_bucket.models.arn}/er-review/*"' in role
    assert "s3:PutObject" not in role


def test_container_runs_the_packaged_handler() -> None:
    model = block("aws_sagemaker_model", "review")
    assert f'SAGEMAKER_PROGRAM          = "{INFERENCE_HANDLER.name}"' in model
    assert '"/opt/ml/model/code"' in model  # where `sagemaker-package` puts code/


def test_new_archive_rolls_the_endpoint_without_downtime() -> None:
    for kind in ("aws_sagemaker_model", "aws_sagemaker_endpoint_configuration"):
        body = block(kind, "review")
        assert "local.model_hash" in body and "create_before_destroy = true" in body


def test_env_output_uses_the_names_the_code_reads() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "supplygraph"
    code = (src / "llm.py").read_text(encoding="utf-8") + \
        (src / "er" / "review_gate.py").read_text(encoding="utf-8")
    for name in re.findall(r"^\s*([A-Z_]+)=", OUTPUTS, flags=re.M):
        assert name in code or name in {"AWS_PROFILE"}, name
