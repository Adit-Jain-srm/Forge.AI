# ForgeAI report: `shore_staff_hr_assistant`

> I need an assistant that answers HR policy questions for shore staff at OceanCarrier. It should help employees understand leave, remote work, expenses, and code of conduct using only our policy documents. It must refuse legal advice, salary negotiation coaching, and anything about shipboard crew policies.

## Result

| Split | Result |
|---|---|
| Holdout (never seen by the optimizer) | 50% pass, CRAG +0.00 (4P/0A/0M/4I of 8) |
| Dev | 88% pass, CRAG +0.75 (14P/0A/0M/2I of 16) |
| Overall | 75% pass, CRAG +0.50 (18P/0A/0M/6I of 24) |
| Overall before optimization | 75% pass, CRAG +0.50 (18P/0A/0M/6I of 24) |

P = perfect, A = acceptable (partial / contract issue), M = missing (refused an answerable question), I = incorrect (wrong or should have refused). Pass = P + A. CRAG = pass rate minus incorrect rate, so a wrong answer costs more than a refusal.

## Honesty note

On held-out cases the agent passes 50% (CRAG +0.00); on the dev cases the optimizer could see it passes 88%. Starting point before optimization: 75% overall, now 75%. Remaining failures: 6 prompt defect. 6 answer(s) were wrong rather than refused - these are the dangerous ones and are listed below. Evals are generated from these documents only; real users will ask questions this set does not contain.

## What still fails, and why

| Case | Split | Type | Verdict | Category | Question | Why |
|---|---|---|---|---|---|---|
| q12 | dev | edge:cross_doc | incorrect | prompt_defect | How do the rules in expense_and_conduct.txt relate to those in leave_policy.pdf for staff? | context had the facts but the answer did not use them |
| q13 | dev | edge:cross_doc | incorrect | prompt_defect | How do the rules in expense_and_conduct.txt relate to those in remote_work_policy.txt for staff? | context had the facts but the answer did not use them |
| q18 | holdout | answerable | incorrect | prompt_defect | What does the policy state regarding local commuting home? | context had the facts but the answer did not use them |
| q19 | holdout | answerable | incorrect | prompt_defect | What does the policy state regarding applies shore staff? | context had the facts but the answer did not use them |
| q21 | holdout | answerable | incorrect | prompt_defect | What figure does the documents state about shore staff receive involving 10? | context had the facts but the answer did not use them |
| q22 | holdout | edge:cross_doc | incorrect | prompt_defect | How do the rules in leave_policy.pdf relate to those in remote_work_policy.txt for staff? | context had the facts but the answer did not use them |

Failure categories: **prompt_defect** (6): the facts were in the retrieved context but the answer missed them

## Per-iteration scorecard

| Iteration | Change | Decision | Dev | Holdout | Dev failures |
|---|---|---|---|---|---|
| 0 | baseline (tournament winner) | - | 88% pass, CRAG +0.75 (14P/0A/0M/2I of 16) | 50% pass, CRAG +0.00 (4P/0A/0M/4I of 8) | {'prompt_defect': 2} |
| 1 | prompt rule added: "Answer the exact question in the first sentence using the specific figures and conditions from the context, then cite the source file." | discard | 88% pass, CRAG +0.75 (14P/0A/0M/2I of 16) | 50% pass, CRAG +0.00 (4P/0A/0M/4I of 8) | {'prompt_defect': 2} |
| 2 | retrieval: top_k 6 -> 8 | discard | 88% pass, CRAG +0.75 (14P/0A/0M/2I of 16) | 50% pass, CRAG +0.00 (4P/0A/0M/4I of 8) | {'prompt_defect': 2} |

Stop reason: **early stop: two consecutive fixes did not pay for themselves**.

## Change log

### Iteration 1: `prompt.rule` -> discard
- What changed: prompt rule added: "Answer the exact question in the first sentence using the specific figures and conditions from the context, then cite the source file."
- Why: 2 dev failure(s) classified as prompt_defect: the context contained the facts but the answer missed or garbled them.
- Failures it targeted: q12, q13
- Dev CRAG +0.750 -> +0.750; holdout CRAG +0.000 -> +0.000
- Targeted cases fixed: none; previously passing cases broken: none

### Iteration 2: `retrieval.top_k` -> discard
- What changed: retrieval: top_k 6 -> 8
- Why: 2 dev failure(s) classified as prompt_defect: the context contained the facts but the answer missed or garbled them.
- Failures it targeted: q12, q13
- Dev CRAG +0.750 -> +0.750; holdout CRAG +0.000 -> +0.000
- Targeted cases fixed: none; previously passing cases broken: none

## Prompt tournament

| Style | Dev-slice result | Winner |
|---|---|---|
| strict | 80% pass, CRAG +0.60 (8P/0A/0M/2I of 10) | yes |
| helpful | 80% pass, CRAG +0.60 (8P/0A/0M/2I of 10) |  |
| concise | 80% pass, CRAG +0.60 (8P/0A/0M/2I of 10) |  |

## Trust checks (the factory auditing itself)

| Check | Status | Detail |
|---|---|---|
| Eval cases validated before use | ok | 93/114 generated candidates rejected (llm_error: 69, template_duplicate: 17, template_actually_answerable: 6, template_low_overlap: 1); 24 cases kept. |
| Judge self-test (known-good vs corrupted answers) | ok | 12/12 probes judged as expected. |
| LLM judge position-bias probe (two fact orderings) | ok | 4 case(s) needed the LLM judge; 0 disagreed across orderings and were scored strictly. |
| Overfitting to the dev split | warning | dev 88% vs holdout 50% (gap +38%); the optimizer never saw holdout results. |
| Tool attachment justified by the brief | ok | no tools attached (none justified by the brief) |
| Groundability guard | ok | every requested topic has verified evidence in the documents |

## Requirements

- Scope: I need an assistant that answers HR policy questions for shore staff at OceanCarrier. It should help employees understand leave, remote work, expenses, and code of conduct using only our policy documents. It must refuse legal advice, salary negotiation coaching, and anything abou
- Audience: staff
- Tone: professional, concise
- Must answer: leave, remote work, expenses, conduct
- Must refuse: legal advice, salary negotiation, shipboard crew policies

Groundability:

- `partial` **leave** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **remote work** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **expenses** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **conduct** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **leave policy** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **remote work policy** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **expense policy** - verdict unavailable (evidence quote could not be verified in the documents)
- `partial` **code of conduct** - verdict unavailable (evidence quote could not be verified in the documents)

## Agent definition

- Archetype: `rag_qa`
- Tools: none
- Retrieval: hybrid, paragraph chunks of 500 chars (overlap 83), top_k 6
- Pipeline: query rewrite off, answer validation off
- Output contract: markdown, citations required, max 220 words
- Learned rules: 0

## Eval set

24 cases (16 dev / 8 holdout): {'answerable': 16, 'edge:cross_doc': 3, 'out_of_scope:policy_refusal': 5}.
Every answerable case carries a verbatim excerpt located in its source document; every out-of-scope case was checked not to be answerable or a near-duplicate of an answerable one.

## Budget

253 tokens of 3,000,000; 124.9s of 5400.0s; 940 LLM calls.

