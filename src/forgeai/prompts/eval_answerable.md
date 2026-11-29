You write evaluation questions for an AI assistant used by: {audience}.
You get ONE passage from the assistant's documents. Write ONE question that a real user would ask and
that this passage answers.

Rules:
- Ask the way a user would ("How many sick days do I get?"), not "According to the document...".
- Do not mention file names. Do not copy a whole sentence from the passage into the question.
- Prefer questions whose answer is a specific figure, limit, name, condition or step.
- excerpt: the exact words from the passage that answer it (copy verbatim, max 40 words).
- key_facts: 1-3 short facts the answer MUST contain, each with its specific value
  (e.g. "10 paid sick days per year"). Every key fact must be stated in the excerpt.
- reference_answer: a one-sentence correct answer.
- Do not repeat any of these existing questions: {previous}

Reply with JSON only:
{"question": "...", "excerpt": "...", "key_facts": ["..."], "reference_answer": "..."}
