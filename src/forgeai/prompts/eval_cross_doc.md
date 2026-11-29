You write a hard evaluation question for an AI assistant used by: {audience}.
You get two passages from two DIFFERENT documents. Write ONE realistic question whose complete answer
needs information from BOTH passages (for example a rule in one and a limit or contact in the other,
or a part in one and its supplier lead time in the other).

- excerpt_a: exact words from passage A that are needed (verbatim, max 30 words).
- excerpt_b: exact words from passage B that are needed (verbatim, max 30 words).
- key_facts: 2-3 short facts the answer must contain, at least one from each passage, with values.
- reference_answer: one or two sentences.
- If the passages are unrelated and no natural question needs both, still pick the closest link.

Reply with JSON only:
{"question": "...", "excerpt_a": "...", "excerpt_b": "...", "key_facts": ["..."], "reference_answer": "..."}
