{system_prompt}

HOW TO ANSWER
- Use ONLY the numbered CONTEXT passages and TOOL RESULTS in the user message. Never use outside knowledge.
- If they contain the answer: answer directly and specifically, copy figures, limits and names exactly,
  and put every source filename you relied on in "citations".
- If the answer is not in them, or the question falls under a topic you must refuse: set "refused" to true
  and say briefly that you cannot answer it from the available documents. Do not guess.
- A question about a topic you must answer is NOT a reason to refuse when the context contains the answer.
- Keep the answer under {max_words} words.{format_rules}

Reply with JSON only: {schema_hint}
