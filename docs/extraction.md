# Supplier extraction (SEC filings) and disruption news (GDELT)

**Problem.** Ownership and sanctions data say who a company *is*; they say nothing about whom it
*depends on*. That lives in prose: annual reports name key suppliers ("We utilize foundries,
such as Taiwan Semiconductor Manufacturing Company Limited, or TSMC…"), and news reports
disruptions. Milestone 4 turns both into typed, auditable graph links.

## Pipeline

```
seeds/sec_filers.csv ─► SEC EDGAR: latest 10-K / 20-F per filer (immutable, downloaded once)
        │
        ▼
 html → text → sentences ─► aliases learned from definitions ("…Limited, or TSMC")
        │                     └ merged across all filings (Intel says "TSMC" but never defines it)
        ▼
 candidate passages: a sentence with a supply cue AND a company name or known alias,
                     plus 3 sentences of preceding context ("Our competitors include:")
        ▼
 extractor ──► RULES (baseline)          ──► POSSIBLE_SUPPLIER  (review queue)
          └──► LLM (Claude, structured)  ──► SUPPLIES
        │      every mention must quote a sentence that occurs verbatim in the filing
        ▼
 name → LEI via GLEIF full-text search + strict name verification, then crawl the supplier's
        parents so the supplier joins the ownership graph
```

### Why two link types

The link type follows the method's measured precision (ontology v0.3). The rule baseline
finds 70 % of supplier relationships but only 56 % of what it finds is right, so its output is
a lead (`POSSIBLE_SUPPLIER`), never an assertion. Claude classifies *every* company in a
passage by its relationship to the filer, and its output is grounded (a hallucinated name or
quote is dropped), so it produces `SUPPLIES`.

## Evaluation

`supplygraph evaluate-extraction [--llm]` on the committed set in `eval/extraction/`:
82 candidate passages from the latest annual reports of 12 filers (Apple, NVIDIA, Intel, TSMC,
ASML, Walmart, Amazon, Unilever, AMD, Qualcomm, Broadcom, Tesla), hand-labelled by reading
every passage: **27 supplier relationships** (8 filers) + 4 marked ambiguous. Apple, Walmart,
Amazon and Unilever name no suppliers in their passages, which is itself realistic.

Unit = (filer, supplier entity), i.e. a graph edge. Labels record what the passage *states*:
Intel → TSMC is gold because Intel writes "we expect to continue to use TSMC and other
third-party foundry suppliers" — in the same section that calls TSMC "a key foundry
competitor".

| System | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Rules baseline (first run) | 0.244 | 0.704 | 0.362 | 19 | 59 | 8 |
| Rules baseline (after two generic parsing fixes) | **0.559** | **0.704** | **0.623** | 19 | 15 | 8 |
| Claude extractor | not yet measured — needs Anthropic credentials (`evaluate-extraction --llm`) | | | | | |
| Teacher: qwen2.5:7b with the Claude prompt (local, `--teacher qwen2.5:7b`) | 0.465 | 0.741 | 0.571 | 20 | 23 | 7 |
| **Trained extractor** (DeBERTa-v3-small, see below; `--model-dir data/models/extractor`) | **0.667** | 0.593 | **0.627** | 16 | 8 | 11 |

**Read the rule numbers as optimistic.** Its two fixes (section headings glued to "The Company"
parsed as company names; flattened subsidiary tables parsed as sentences) were found by reading
this set's false positives, and with 27 relationships there is no held-out split. They are
generic bugs, not tuned rules — but the honest comparison for the LLM is on new filings.

What the baseline cannot do (the remaining 15 false positives, by kind):

| Kind | Example |
|---|---|
| Customer, not supplier | AMD's "product purchase agreement with OpenAI"; TSMC's award *to* ASML ("TSMC Supplier Excellence Award") |
| Partner / JV | Intel's "strategic collaboration with UMC"; NXP and EDB in TSMC's SSMC joint venture |
| Capability, not supply | Intel: "few foundries capable … currently only TSMC and Samsung" |
| Software dependency | AMD and NVIDIA on Microsoft |
| Not a company | "Works Council of ASML Netherlands B.V.", "Euronext Amsterdam" (glossary) |

…and its 8 misses: names without a corporate suffix (Fabrinet, Panasonic, Foxconn Technology
Group, Qualcomm's "GlobalFoundries" and "Micron Technology"), and sentences without a supply
keyword ("we utilize TSMC, UMC and Samsung … for the production of our ICs").

### Trained extractor (NER + relation typing in one model)

`ingest-training-filings` → `label-training-set` → `train-extractor` →
`evaluate-extraction --model-dir data/models/extractor`. Code: `extract/training.py` (data,
no torch), `extract/teacher.py`, `extract/model.py`.

**Model.** One token classifier tags every company mention in a passage `SUPPLIER` (the filer
obtains goods or services from it) or `ORG` (any other company), the rest `O` — named-entity
recognition and the relation to the filer in a single pass. Input: `[CLS] filer name [SEP]
passage window [SEP]` (384 tokens, stride 96), so the model can tell the filer from other
companies. Decoding finds entity boundaries first (P(not O) > 0.5) and then types the whole
span by its summed SUPPLIER vs ORG probability. Its spans go through the same grounding,
alias and name → LEI steps as the other two extractors.

**Training data, without the gold set.** The latest annual reports of **101 other companies**
(semiconductors, hardware, autos and batteries, industrials, consumer goods, pharma and
medtech; `seeds/training_filers.csv`) give 556 candidate passages from 95 filers. The test
filers can never leak in: `ingest-training-filings` refuses any CIK in the gold set, and a test
checks the committed list. Labels come from a **teacher**: qwen2.5:7b (local, free) running
the Claude extractor's exact system prompt and output schema — 478 supplier relations and
833 competitor / customer / partner / other relations, which are the hard negatives. Dev =
11 held-out *filers* (63 passages; split by filer, never by passage, because passages of one
10-K share boilerplate). Epoch and threshold are chosen on dev teacher labels only; the gold
set was scored once, with the final model.

**What it took to get there (all decided on dev or on the training labels):**

| Run | Change | Dev F1 vs teacher |
|---|---|---:|
| 1 | DeBERTa-v3-small, fp16, unweighted loss | 0.40 |
| 2 | bf16 (DeBERTa-v3 overflows in fp16), entity tokens weighted ×5 (97 % of tokens are O) | 0.67 |
| final | span-level decoding (argmax split 38 of 223 adjacent dev spans, e.g. "MACOM" + "Technology Solutions"); generic phrases dropped from labels and predictions (49 of the teacher's 478 training "suppliers" were phrases like "third-party manufacturers") | 0.64 |

The final run's dev F1 is not higher than run 2's, but its errors are of a better kind (no
fragments, no generic phrases), and both changes are justified by what is *in* the training
data, not by a score. Honesty note: the fragmentation was first noticed on a test passage
(NVIDIA) and then confirmed on dev before anything was changed; the generic-phrase problem
was visible in the teacher's test errors and then counted in the training labels. Treat the
test number as slightly optimistic, like the rule baseline's.

**Result on the gold set.** The student has the **highest precision** of the three systems
(0.667, against 0.559 for rules and 0.465 for its own teacher) and **ties the rules on F1**
(0.627 vs 0.623 — one relationship apart, noise at this size). It **beats its teacher** by
0.06 F1 and 0.20 precision: training on many filers averages out the teacher's per-passage
mistakes (it keeps far fewer competitors, acquisitions and generic phrases).

Its 8 false positives: three are Qualcomm's assembly and test suppliers (Amkor, SPIL,
STATS ChipPAC) which Qualcomm's passage does state — the gold set has these rows for Broadcom
but not for Qualcomm, so this is probably a gold omission (not edited; see the rules above);
the rest are a TSMC subsidiary (JASM), an acquisition (Alphawave), and names in a goodwill
table, a subsidiary list and a glossary. Its 11 misses: all six of NVIDIA's suppliers and four
of Broadcom's. The model does tag them SUPPLIER, but with scores of 0.55–0.79, under the 0.8
threshold chosen on dev — it is under-confident on these filers. A lower threshold would
recover them; choosing it from this table would be tuning on the test set, so it stays.

**Not shipped to the graph.** The trained model only runs in evaluation: it does not beat the
rules clearly enough to justify a third extraction method (and a new rule for which link type
it writes). Next steps that would: a larger gold set with a held-out split, DeBERTa-v3-base,
and calibrating the threshold on a bigger dev set.

### Entity linking (name → LEI), checked on the live run

GLEIF's full-text search returns loose candidates; acceptance is strict. Bugs found on real
names, each now a regression test:

| Name in filing | Naive result | Why | Fix |
|---|---|---|---|
| Samsung Electronics Co., Ltd. | ambiguous with the *Greek* subsidiary | Greek words vanish in normalization → "samsung electronics" | ignore name variants in scripts the normalizer can't read |
| GLOBALFOUNDRIES Inc. | ambiguous with GLOBALFOUNDRIES **U.S.** Inc. | single letters "u s" dropped | compare full names incl. legal form |
| Contemporary Amperex Technology Co. Limited (CATL) | Contemporary Amperex Technology **AG** (German subsidiary) | same words, different legal entity | a stated legal form must be compatible → left unresolved |
| Microsoft Corporation | a Belgian entity named "Microsoft" | normalized query only | search both the normalized and the written name |

Live result: 29 supplier names, 23 resolved; the 6 unresolved are CATL (the Chinese parent
isn't findable by its English name in GLEIF) and five non-suppliers.

### Known limitations

- **Candidate-filter recall is not measured.** Gold labels come from candidate passages, so a
  supplier named only in a sentence the filter skips is invisible to both extractor and gold
  (e.g. AMD: "SPIL and KYEC provide ATMP services" — no supply keyword).
- **Small gold set** (27 relationships, mostly semiconductors). Large-cap 10-Ks rarely name
  suppliers; adding automotive and pharma filers would broaden it.
- **One filing per company** (the latest). Supplier lists change year to year; history is a
  natural next step.

## Disruption news (GDELT)

GDELT publishes a Global Knowledge Graph file every 15 minutes with organizations and coded
themes already extracted. We read the raw files (the DOC search API rate-limits shared IPs
into uselessness), keep articles with a disruption theme from an explicit allow-list
(`NATURAL_DISASTER*`, `STRIKE`, `SHORTAGE`, `SANCTIONS`, `CYBER_ATTACK`, `DISASTER_FIRE`,
`MANMADE_DISASTER`, `POWER_OUTAGE`, `BLOCKADE`, `ECON_BANKRUPTCY`), and match their
organizations to **watchlist** companies (seeds, filers, and both ends of asserted `SUPPLIES`
links) by exact normalized name or filing-defined alias.

What a manual check of the live links showed, and what changed:

| | Company links (24 h) | Relevant disruption signals (judged from headlines) |
|---|---:|---|
| First version: article-level themes | 221 | ~4 in a sample of 40 (≈ 1 in 10) |
| + organization within 400 chars of a disruption theme, syndicated copies merged, watchlist from asserted links only | 14 | 5 of 14 |

The entity side was fine — "nvidia" really is NVIDIA. The noise was relevance: GDELT tags
themes per *article*, so a market wrap with one "storm" metaphor became a natural disaster
"mentioning" NVIDIA; one story syndicated 20 times became 20 events; and the rule baseline's
false suppliers (Microsoft) put unrelated companies under monitoring. Even after the fixes,
`MENTIONED_IN` is a **signal, not evidence** — the ontology says so, and nothing downstream
treats it as an assertion. The next step is an LLM relevance classifier with its own labelled
set, not more theme rules.
