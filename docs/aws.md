# SupplyGraph on AWS: Claude on Bedrock, the review gate on SageMaker

Two independent switches, both off by default ([ADR 0023](adr/0023-aws-bedrock-provider-sagemaker-review-gate.md)):

| Switch | Off (default) | On |
|---|---|---|
| `SUPPLYGRAPH_LLM_PROVIDER` | `anthropic`: the Claude API | `bedrock`: Claude through Amazon Bedrock's Messages API (`bedrock-mantle`) |
| `SUPPLYGRAPH_REVIEW_GATE` | `off`: rule review band | `local` (model file) or `sagemaker` (serverless endpoint) |

## Claude on Bedrock

Every Claude caller (ER adjudication, supplier extraction, the agent, the eval judge) gets its
client and request options from `supplygraph/llm.py`, so one variable moves all of them.

```powershell
pip install -e ".[aws]"
$env:SUPPLYGRAPH_LLM_PROVIDER = "bedrock"
$env:AWS_REGION = "eu-west-3"        # any region serving bedrock-mantle
$env:AWS_PROFILE = "supplygraph"     # or AWS_ACCESS_KEY_ID / _SECRET_ACCESS_KEY, SSO, IRSA
supplygraph ask "Which suppliers of ASML are exposed to sanctions?"
supplygraph evaluate-agent           # same eval, now on Bedrock
```

What changes and what does not:

- **Model ids.** Requests send `anthropic.claude-opus-5-5`; everything recorded (LLM caches,
  action actors, eval metadata) keeps `claude-opus-5-5`. Switching provider therefore reuses
  cached ER verdicts and keeps one eval history.
- **Refusal fallback.** Bedrock has no server-side `fallbacks`. The Bedrock client carries the
  SDK's `BetaRefusalFallbackMiddleware` instead: a declined request is re-run on
  `anthropic.claude-opus-4-8` (`SUPPLYGRAPH_BEDROCK_FALLBACK_MODEL`). An agent session is one
  fallback scope, so once it falls back, its later turns stay on the fallback model.
- **Unchanged:** structured outputs (`messages.parse`), effort, prompt caching, tool use.
  SupplyGraph uses no feature Bedrock lacks (Batches, Files API, server tools).
- **Access.** Claude Opus 4.8 is open to every Bedrock account; check Opus 5.5 under
  *Model access* in the Bedrock console. IAM: `bedrock-mantle:CreateInference`.

## The ER review gate on SageMaker

Candidates scoring 0.90-0.97 go to Claude or an analyst. On the test split, most are not
matches. A logistic regression over the candidate's features (scores, country relation, name
shape; never identifiers), trained on the dev split, drops the unlikely ones before they are
queued. Measured on test:

| Test split | Review queue | True matches in it |
|---|---:|---:|
| Rule band (0.90 <= score < 0.97) | 44 | 14 |
| Rule band + learned gate (p >= 0.66, chosen on dev) | **22** | **14** |

Auto-match is unchanged (a learned score did not beat it). Details and the dev numbers:
[entity-resolution.md](entity-resolution.md#learned-review-gate).

```powershell
pip install -e ".[aws,ml]"
supplygraph train-review-model            # dev-trained; prints dev + test queues
supplygraph resolve --review-gate local   # same model, scored in-process
supplygraph sagemaker-package             # data/models/er_review_model.tar.gz
```

The archive holds `model.json`, `code/inference.py` (the handler for SageMaker's managed
scikit-learn container) and `code/learned.py`, which is `supplygraph/er/learned.py` copied
verbatim. The endpoint and `resolve --review-gate local` therefore score with the same code.
That file is stdlib-only and written in Python 3.9 syntax, the container's Python, and tests
enforce both rules.

### Deploy

```powershell
aws configure sso --profile supplygraph   # or: aws configure --profile supplygraph
cd deploy/aws
terraform init
terraform apply -var aws_profile=supplygraph   # -var app_user_name=<iam user> to attach the policy
terraform output -raw env                      # lines for .env
supplygraph resolve --review-gate sagemaker
```

Terraform creates a private, encrypted S3 bucket for the archive, the SageMaker execution
role (reads `er-review/*` only), the model on AWS's scikit-learn image, a **serverless**
endpoint (2 GB, concurrency 2) and `supplygraph-app-<region>`. That policy lets the app call
this endpoint and Claude on Bedrock. A new archive gets a new S3 key, model and endpoint
config; the endpoint switches to them without downtime.

**Cost.** A serverless endpoint bills per request and per GB-second of compute, so it costs
nothing while idle. Expect a cold start of a few seconds on the first call after idle. A
`resolve` run is one call per 200 review-band candidates. `terraform destroy` removes
everything, bucket included.

**Failure is safe.** If the endpoint is down, throttled or returns something malformed,
`resolve` logs it and queues the whole rule band. The gate only ever removes candidates
from the queue; it never adds a match.

## Open items

- **Live run, SageMaker: done (2026-12-18).** Deployed with this Terraform to eu-north-1
  (`-var region=eu-north-1`), then destroyed. Every top candidate of the ER eval population
  (666) was scored by the endpoint and by the local model in 4 calls of 200: identical keep /
  queue decisions (216 kept by both, threshold 0.66), largest probability difference 7e-18,
  2.5 s for all 666 once warm. First provisioning of the serverless endpoint took ~15 min.
- **Live run, Bedrock: not possible on the test account.** It is a free-plan account; Claude on
  Bedrock returns 403 "not available for this account" there. The Bedrock path is tested
  offline only (real client over a fake transport, SigV4 signing and fallback middleware
  included). `evaluate-agent` on Bedrock is still to run on an account with Claude access.
- **Bedrock IAM resource.** `bedrock-mantle:CreateInference` is granted on `*` until the
  model ARN format is confirmed against a live AccessDenied, then narrowed to the two models.
