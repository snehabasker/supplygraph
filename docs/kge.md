# Knowledge-graph embeddings on the GLEIF relationship graph

`supplygraph ingest-gleif-rr` downloads GLEIF's relationship-record golden copy;
`supplygraph evaluate-kge` builds a link-prediction benchmark from it, scores three rule
baselines and trains ComplEx embeddings (DistMult optional). Code: `src/supplygraph/kge/`.

## Why this benchmark, and not supplygraph's own graph

The supplier graph (278 companies, ~30 supplier edges) is too small to learn from: popularity
beats collaborative filtering there, and docs/risk.md records the decision not to train a
graph neural network on it. GLEIF's Level-2 data is the same kind of knowledge — legal
entities and how they hang together — at a scale where a learned model has something to learn:

| | |
|---|---:|
| Active LEI-to-LEI relationships (golden copy of 2026-12-19) | 492,103 |
| Entities | 358,807 |
| Relationship types | 6 |
| Split (random by triple, seed 0) | 455,872 train / 17,703 valid / 18,528 test |
| Valid/test triples moved to train (an entity unseen in train cannot be ranked) | 12,979 |

| Relationship | Triples | Question it answers |
|---|---:|---|
| IS_FUND-MANAGED_BY | 150,805 | who manages this fund? |
| IS_ULTIMATELY_CONSOLIDATED_BY | 134,275 | who is the ultimate parent? |
| IS_DIRECTLY_CONSOLIDATED_BY | 128,104 | who is the direct parent? |
| IS_SUBFUND_OF | 75,481 | which umbrella fund is this a sub-fund of? |
| IS_INTERNATIONAL_BRANCH_OF | 2,018 | whose branch is this? |
| IS_FEEDER_TO | 1,420 | which master fund does this feeder invest in? |

Task: tail prediction (h, r, ?) — "who is on the other end of this relationship?". Metric:
filtered MRR and Hits@k over **all 358,807 entities** (other true answers removed before
ranking; ties count half, so a constant scorer gets the random rank).

## Baselines first

A random triple split of this graph has shortcuts, so the baselines are there to show how much
a model could score without learning anything general:

* **popularity** — the most frequent tails of r (the largest fund managers, the largest groups);
* **copy rule** — an entity already linked to h by *another* relationship first: the direct
  parent is very often also the ultimate parent, and a random split puts one of the pair in
  train and the other in test;
* **2-hop rule** — a small rule miner: candidates supported by the copy rule, by a path
  (h → x → t: "my direct parent's ultimate parent") or by siblings (h → x ← s → t: "my sister
  sub-funds' manager"), ranked by number of supporting facts, then popularity.

| System (test, 18,528 queries) | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---:|---:|---:|---:|
| popularity | 0.019 | 0.005 | 0.013 | 0.042 |
| copy rule | 0.486 | 0.474 | 0.482 | 0.503 |
| 2-hop rule | **0.838** | **0.795** | 0.872 | 0.908 |
| ComplEx (best of 8 epochs on valid) | 0.789 | 0.735 | 0.830 | 0.873 |
| ComplEx + rules (hybrid) | 0.836 | 0.784 | **0.878** | **0.917** |

| Mean rank (test) | popularity | copy rule | 2-hop rule | ComplEx | ComplEx + rules |
|---|---:|---:|---:|---:|---:|
| | 34,866 | 6,515 | 5,511 | 1,490 | **1,266** |

Per relationship (test MRR):

| Relationship | queries | copy rule | 2-hop rule | ComplEx | ComplEx + rules |
|---|---:|---:|---:|---:|---:|
| IS_DIRECTLY_CONSOLIDATED_BY | 5,956 | 0.743 | 0.838 | 0.818 | **0.841** |
| IS_ULTIMATELY_CONSOLIDATED_BY | 5,824 | 0.753 | **0.969** | 0.903 | 0.948 |
| IS_FUND-MANAGED_BY | 3,638 | 0.027 | 0.826 | 0.754 | **0.844** |
| IS_SUBFUND_OF | 3,033 | 0.026 | 0.615 | 0.567 | **0.618** |
| IS_FEEDER_TO | 68 | 0.013 | 0.242 | 0.231 | **0.246** |
| IS_INTERNATIONAL_BRANCH_OF | 9 | 0.815 | 0.815 | 0.234 | **0.834** |

Valid MRR per epoch (2,000-query sample): 0.470, 0.654, 0.699, 0.750, 0.773, 0.781, 0.784,
0.784 — converged; a 12-epoch run stopped at epoch 8 showed the same curve.

## Models

ComplEx (Trouillon et al. 2016), trained as Lacroix et al. (2018) recommend: 1-N scoring (every
query against all entities, softmax cross-entropy), reciprocal relations so heads are learned
too, N3 regularization, Adagrad. Rank 128 (complex), batch 256, lr 0.1, N3 weight 5e-3. After
every epoch a fixed sample of 2,000 valid queries is scored and the best epoch is kept — model
selection never sees the test split. DistMult (`--model distmult`, same training) is
implemented as the ablation that cannot model direction — its score is symmetric in head and
tail — but was not run for this report.

Scoring is a matrix product, so filtered ranking over 358k candidates runs on a laptop GPU
(RTX 5050, 8 GB).

**Hybrid (rules + embeddings).** Rule-supported candidates first, ordered by support and then
by the embedding score instead of popularity; when the rules propose nothing, the embedding
alone ranks all entities.

## What the numbers say

1. **The rules are the bar, not popularity.** Popularity (0.019) would make any model look
   good. The copy rule alone reaches 0.486 because of how the split works, and a three-pattern
   rule miner reaches 0.838.
2. **ComplEx alone does not beat the rule miner on MRR (0.789 vs 0.838).** Where the answer
   is a fact two hops away, an explicit rule is exact and an embedding only approximates it.
3. **But the embedding is far better when the rules have nothing to say:** mean rank 1,490
   against 5,511. The rules fall back to popularity and put the answer thousands of places
   down; the embedding still puts it near the top.
4. **The hybrid gets both:** it ties the rule miner on MRR (0.836 vs 0.838 — within one-seed
   noise), and is best on Hits@3, Hits@10 and mean rank. Per relationship it wins on fund
   managers (0.844 vs 0.826) and direct parents, and loses on ultimate parents (0.948 vs
   0.969), where popularity is a better tie-breaker among rule candidates than the embedding.

**Decision.** As a ranking model on its own, ComplEx is not better than three explicit rules
here, and nothing in supplygraph consumes it. If GLEIF link prediction were needed (e.g. "who
probably owns this newly registered entity?"), the hybrid is the version to use: rules for
precision, embeddings for coverage.

## Limitations

- **Transductive.** Entities never seen in training cannot be ranked (12,979 valid/test triples
  were moved to train for that reason); new LEIs need retraining or an inductive model.
- **Structure only.** No entity attributes (country, legal form, names) are used; the
  `lei2` golden copy (3.5 M records) would add them.
- **Random triple split.** It is the standard protocol, but it is what creates the copy-rule
  shortcut; a time-based split (relationships registered after a date) would be the
  deployment-like test.
- **One seed.** Differences of a few thousandths of MRR are within run-to-run noise.
