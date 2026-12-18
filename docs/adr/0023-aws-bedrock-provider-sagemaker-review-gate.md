# 0023. AWS: Claude on Bedrock as a provider switch, a learned review gate on SageMaker

**Status:** Accepted (M19). Extends [0005](0005-entity-resolution-identifiers-first.md); keeps
[0007](0007-explainable-risk-propagation-no-gnn.md) (risk stays rule-based).

## Context
Claude was reached only through the Anthropic API, with four callers each building their own
client. Teams that run on AWS want Claude inside their account's IAM, billing and network
boundary, through Amazon Bedrock.

Separately, entity resolution sends every candidate scoring 0.90-0.97 to review (Claude or an
analyst). On the test split that is 44 candidates, of which 14 are matches. Each one costs a
Claude call or an analyst's time. Nothing in SupplyGraph had a trained model to serve, so
"put it on SageMaker" first needed a model worth serving.

## Decision
- **One provider switch, `SUPPLYGRAPH_LLM_PROVIDER` (`anthropic` | `bedrock`), in `llm.py`.**
  Callers get their client, the request's model id and the fallback options from it. Bedrock
  uses the SDK's `AnthropicBedrockMantle` client (the Messages API on `bedrock-mantle`, SigV4).
  Recorded model names stay bare (`claude-opus-5-5`), so caches and eval history carry over.
- **Refusal fallback moves client-side on Bedrock**, which has no server-side `fallbacks`:
  `BetaRefusalFallbackMiddleware` (default fallback Claude Opus 4.8, open to all Bedrock
  accounts), with one `BetaFallbackState` per agent session so a fallen-back session stays put.
- **A learned review gate, not a learned matcher.** A logistic regression over candidate
  features, trained on the dev split, with its threshold chosen on 5-fold cross-validated dev
  probabilities (keep >= 95 % of the dev band's true matches). It gave no gain at
  auto-match (identical test precision/recall), so auto-match stays rule-based. It halves the
  test review queue (44 -> 22) and keeps all 14 true matches, so it gates the review band only.
- **Scoring code is shared, not duplicated.** `er/learned.py` is stdlib-only and copied
  verbatim into the SageMaker archive next to the handler. The model is a JSON file of weights
  rather than a pickle, so the managed scikit-learn container needs no matching library
  version, and the archive is byte-for-byte reproducible.
- **Serverless endpoint, deployed with Terraform** (`deploy/aws`), separate from the kind
  module. It costs nothing while idle; IAM is least privilege (the endpoint reads one S3
  prefix; the app may invoke only this endpoint).
- **The gate fails open to review.** Any scoring failure queues the whole rule band; the gate
  never adds a candidate and never makes a match. Analyst decisions are applied before it.

## Consequences
- `resolve --review-gate local|sagemaker` (or `SUPPLYGRAPH_REVIEW_GATE`) records gated
  candidates as `no_match` / `REVIEW_GATE` in `er_candidates`, with probability and threshold
  in `reasoning`. Match link methods (the ontology) are unchanged.
- The gate depends on the eval set's labels. Rebuilding the eval set means retraining
  (`train-review-model`) and redeploying the archive; the model records the eval-set fingerprint.
- Container Python (3.9 for scikit-learn 1.2-1) bounds the syntax of two files; a test parses
  them with the 3.9 grammar.
- Bedrock IAM is granted on `*` for the single `bedrock-mantle:CreateInference` action until
  the model ARN format is confirmed on a live account.
