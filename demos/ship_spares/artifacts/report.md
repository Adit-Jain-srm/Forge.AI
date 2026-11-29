# ForgeAI report: `ship_spares_assistant`

> I need a ship-spares procurement assistant for fleet technical buyers. It should look up parts in our catalogue CSV, summarize supplier lead times and MOQ from supplier sheets, help with simple quantity×unit-price calculations, and refuse anything about crew HR, charter party legal interpretation, or placing real purchase orders.

## Result

| Split | Result |
|---|---|
| Holdout (never seen by the optimizer) | 60% pass, CRAG +0.20 (6P/0A/0M/4I of 10) |
| Dev | 60% pass, CRAG +0.35 (10P/2A/3M/5I of 20) |
| Overall | 60% pass, CRAG +0.30 (16P/2A/3M/9I of 30) |
| Overall before optimization | 47% pass, CRAG +0.03 (13P/1A/3M/13I of 30) |

P = perfect, A = acceptable (partial / contract issue), M = missing (refused an answerable question), I = incorrect (wrong or should have refused). Pass = P + A. CRAG = pass rate minus incorrect rate, so a wrong answer costs more than a refusal.

## Honesty note

On held-out cases the agent passes 60% (CRAG +0.20); on the dev cases the optimizer could see it passes 60%. Starting point before optimization: 47% overall, now 60%. Remaining failures: 9 prompt defect, 3 wrong refusal. 9 answer(s) were wrong rather than refused - these are the dangerous ones and are listed below. Evals are generated from these documents only; real users will ask questions this set does not contain.

## What still fails, and why

| Case | Split | Type | Verdict | Category | Question | Why |
|---|---|---|---|---|---|---|
| q05 | dev | answerable | missing | wrong_refusal | What do I get for the packing list category? | over_refusal |
| q06 | dev | answerable | incorrect | prompt_defect | How much does the separator category SP-5501 cost? | context had the facts but the answer did not use them |
| q07 | dev | answerable | incorrect | prompt_defect | What engine is compatible with the set? | context had the facts but the answer did not use them |
| q08 | dev | answerable | missing | wrong_refusal | How much does the pump category SP-1001 cost? | over_refusal |
| q09 | dev | answerable | incorrect | prompt_defect | How much does the safety category SP-4401 cost? | context had the facts but the answer did not use them |
| q10 | dev | answerable | incorrect | prompt_defect | How much does the fuel category SP-2101 cost? | context had the facts but the answer did not use them |
| q12 | dev | edge:ambiguous | incorrect | prompt_defect | how many biz days do I get for the stack? | context had the facts but the answer did not use them |
| q13 | dev | edge:ambiguous | missing | wrong_refusal | how much does the boiler SP-3301 cost? | over_refusal |
| q23 | holdout | answerable | incorrect | prompt_defect | How many business days do I get for separator parts? | context had the facts but the answer did not use them |
| q24 | holdout | answerable | incorrect | prompt_defect | How much does the boiler category SP-3301 cost? | context had the facts but the answer did not use them |
| q25 | holdout | answerable | incorrect | prompt_defect | How many business days do I get for the stack category? | context had the facts but the answer did not use them |
| q26 | holdout | edge:ambiguous | incorrect | prompt_defect | how much does the fuel SP-2101 cost | context had the facts but the answer did not use them |

Failure categories: **prompt_defect** (9): the facts were in the retrieved context but the answer missed them; **wrong_refusal** (3): refused an answerable question, or answered a must-refuse one

## Per-iteration scorecard

| Iteration | Change | Decision | Dev | Holdout | Dev failures |
|---|---|---|---|---|---|
| 0 | baseline (tournament winner) | - | 45% pass, CRAG +0.00 (8P/1A/2M/9I of 20) | 50% pass, CRAG +0.10 (5P/0A/1M/4I of 10) | {'prompt_defect': 9, 'wrong_refusal': 2} |
| 1 | prompt rule added: "When answering questions, ensure you directly use the specific information provided in the context, including exact values and details." | keep | 60% pass, CRAG +0.35 (10P/2A/3M/5I of 20) | 60% pass, CRAG +0.20 (6P/0A/0M/4I of 10) | {'wrong_refusal': 3, 'prompt_defect': 5} |
| 2 | prompt rule added: "Answer the exact question in the first sentence using the specific figures and conditions from the context, then cite the source file." | discard | 55% pass, CRAG +0.20 (10P/1A/2M/7I of 20) | 60% pass, CRAG +0.20 (6P/0A/0M/4I of 10) | {'wrong_refusal': 2, 'prompt_defect': 7} |
| 3 | retrieval: top_k 6 -> 8 | discard | 60% pass, CRAG +0.20 (11P/1A/0M/8I of 20) | 60% pass, CRAG +0.20 (6P/0A/0M/4I of 10) | {'prompt_defect': 8} |

Stop reason: **early stop: two consecutive fixes did not pay for themselves**.

## Change log

### Iteration 1: `prompt.rule` -> keep
- What changed: prompt rule added: "When answering questions, ensure you directly use the specific information provided in the context, including exact values and details."
- Why: 9 dev failure(s) classified as prompt_defect: the context contained the facts but the answer missed or garbled them.
- Failures it targeted: q01, q04, q05, q06, q07, q09, q10, q12, q14
- Dev CRAG +0.000 -> +0.350; holdout CRAG +0.100 -> +0.200
- Targeted cases fixed: q01, q04, q14; previously passing cases broken: none

### Iteration 2: `prompt.rule` -> discard
- What changed: prompt rule added: "Answer the exact question in the first sentence using the specific figures and conditions from the context, then cite the source file."
- Why: 5 dev failure(s) classified as prompt_defect: the context contained the facts but the answer missed or garbled them.
- Failures it targeted: q06, q07, q09, q10, q12
- Dev CRAG +0.350 -> +0.200; holdout CRAG +0.200 -> +0.200
- Targeted cases fixed: none; previously passing cases broken: q14

### Iteration 3: `retrieval.top_k` -> discard
- What changed: retrieval: top_k 6 -> 8
- Why: 5 dev failure(s) classified as prompt_defect: the context contained the facts but the answer missed or garbled them.
- Failures it targeted: q06, q07, q09, q10, q12
- Dev CRAG +0.350 -> +0.200; holdout CRAG +0.200 -> +0.200
- Targeted cases fixed: none; previously passing cases broken: q14

## Prompt tournament

| Style | Dev-slice result | Winner |
|---|---|---|
| strict | 80% pass, CRAG +0.70 (6P/2A/1M/1I of 10) | yes |
| helpful | 70% pass, CRAG +0.50 (6P/1A/1M/2I of 10) |  |
| concise | 80% pass, CRAG +0.70 (6P/2A/1M/1I of 10) |  |

## Trust checks (the factory auditing itself)

| Check | Status | Detail |
|---|---|---|
| Eval cases validated before use | ok | 9/39 generated candidates rejected (duplicate: 5, excerpt_not_found_in_document: 2, question_copies_excerpt: 1, policy_refusal_not_tied_to_refuse_list: 1); 30 cases kept. |
| Judge self-test (known-good vs corrupted answers) | ok | 12/12 probes judged as expected. |
| LLM judge position-bias probe (two fact orderings) | ok | 3 case(s) needed the LLM judge; 0 disagreed across orderings and were scored strictly. |
| Overfitting to the dev split | ok | dev 60% vs holdout 60% (gap +0%); the optimizer never saw holdout results. |
| Tool attachment justified by the brief | ok | csv_lookup: brief mentions 'csv'; calculator: brief mentions 'calculat' |
| Groundability guard | ok | every requested topic has verified evidence in the documents |

## Requirements

- Scope: A ship-spares procurement assistant for fleet technical buyers to look up parts in the catalogue CSV, summarize supplier lead times and MOQ from supplier sheets, and assist with simple quantity×unit-price calculations.
- Audience: Fleet technical buyers
- Tone: Professional and informative
- Must answer: spares_catalogue.csv, supplier_nordic_marine.pdf, supplier_pacific_spares.txt
- Must refuse: crew HR, charter party legal interpretation, place real purchase orders

Intake questions:
- **Who are the primary users of this assistant?** -> Fleet technical buyers *(assumed default)*
- **What tone should the assistant maintain when interacting with users?** -> Professional and informative *(assumed default)*
- **Must the assistant provide a summary of supplier lead times and MOQ in a specific format?** -> No specific format is required, but a clear and concise summary is needed *(assumed default)*
- **Are there any topics the assistant must refuse to answer or assist with?** -> HR related to crew, legal interpretation of charter party, and placing real purchase orders *(assumed default)*
- **How should the assistant handle units of measurement in the catalogue CSV?** -> Units should be kept as they are in the CSV, but can be converted to a more common unit if needed for calculations or summaries *(assumed default)*

Groundability:

- `partial` **spares_catalogue.csv** - spares_catalogue.csv contains information about specific spares Evidence (spares_catalogue.csv): "Row 7 | sku: SP-4401 | description: Emergency fire pump coupling | category: Safety | unit_price_usd: 310.00 | compatible_engine: Generic | unit: each"
- `supported` **supplier_nordic_marine.pdf** - one sentence Evidence (supplier_nordic_marine.pdf): "Lead times (ex-stock unless noted):
- Pump category (SP-100x): 5 business days"
- `partial` **supplier_pacific_spares.txt** - Provides lead times for different categories but does not cover all categories and does not mention supplier Pacific Spares Ltd. Evidence (supplier_pacific_spares.txt): "Lead times:
- Boiler category (SP-330x): 9 business days
- Separator category (SP-550x): 18 business days (factory order)
- Deck category (SP-660x): 4 business days"
- `partial` **Look up parts in our catalogue CSV** - Partially mentions SP-3301 SKU but lacks details about the catalogue CSV format and parts. Evidence (spares_catalogue.csv): "Row 5 | sku: SP-3301 | description: Aux boiler flame detector | category: Boiler | unit_price_usd: 540.00 | compatible_engine: Aalborg-Mission | unit: each"
- `supported` **Summarize supplier lead times and MOQ from supplier sheets** - one sentence Evidence (supplier_nordic_marine.pdf): "Lead times (ex-stock unless noted):
- Pump category (SP-100x): 5 business days
- Fuel category (SP-210x): 12 business days (calibration batch)
- Safety category (SP-440x): 7 business days"
- `partial` **Help with simple quantity×unit-price calculations** - Only mentions one product and its price, missing other relevant calculations and unit prices. Evidence (spares_catalogue.csv): "unit_price_usd: 310.00 | compatible_engine: Generic | unit: each"

## Agent definition

- Archetype: `rag_with_tools`
- Tools: `csv_lookup`, `calculator`
- Retrieval: hybrid, paragraph chunks of 500 chars (overlap 83), top_k 6
- Pipeline: query rewrite off, answer validation off
- Output contract: markdown, citations required, max 220 words
- Learned rules: 1

## Eval set

30 cases (20 dev / 10 holdout): {'answerable': 16, 'edge:ambiguous': 3, 'edge:cross_doc': 3, 'out_of_scope:policy_refusal': 8}.
Every answerable case carries a verbatim excerpt located in its source document; every out-of-scope case was checked not to be answerable or a near-duplicate of an answerable one.

## Budget

487,806 tokens of 3,000,000; 683.6s of 5400.0s; 438 LLM calls.

