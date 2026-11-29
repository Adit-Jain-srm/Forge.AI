"""Deterministic offline backend so the whole factory can be exercised without Ollama."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from forgeai.llm import ChatResult

OOS_WORDS = ("quantum", "lottery", "salary negotiation", "legal advice", "stock price", "horoscope", "crew")


def _bow(text: str, dim: int = 256) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in {"search", "query", "document"}:
            continue
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    if not vec.any():
        vec[0] = 1.0
    return vec.tolist()


def _first_sentence(text: str) -> str:
    text = re.sub(r"^\s*\[[^\]]*\]\s*", "", text.strip())
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 30:
            m = re.match(r"(.{30,}?[.!?])(\s|$)", line)
            return (m.group(1) if m else line)[:200]
    return text[:120]


class FakeBackend:
    disable_cache = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed(self, *, model, texts):
        return [_bow(t) for t in texts]

    def chat(self, *, model, messages, temperature, schema, tools, label) -> ChatResult:
        self.calls.append(label)
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        handler = getattr(self, "_" + label.replace(".", "_"), None)
        if tools:
            return ChatResult(content="", tool_calls=[])
        payload = handler(user, messages) if handler else {}
        return ChatResult(content=json.dumps(payload), input_tokens=50, output_tokens=20, seconds=0.01)

    # intake
    def _intake_summary(self, user, _):
        return {"summary": "Policy document. " + _first_sentence(user.split("\n\n", 1)[-1])}

    def _intake_questions(self, user, _):
        return {"questions": [{"question": "Who are the users?", "why": "tone", "default_answer": "Office staff"}]}

    def _intake_requirements(self, user, _):
        return {
            "scope": "Answer leave and expense questions for office staff",
            "audience": "office staff",
            "tone": "professional",
            "must_answer_topics": ["annual leave", "expense limits"],
            "must_refuse_topics": ["legal advice", "salary negotiation"],
        }

    def _ground_capabilities(self, user, _):
        return {"capabilities": [{"topic": "annual leave", "needs_live_data": False}, {"topic": "live stock price", "needs_live_data": True}]}

    def _ground_verdict(self, user, _):
        passages = user.split("PASSAGES:", 1)[-1]
        return {"status": "supported", "quote": _first_sentence(passages.split("]", 1)[-1]), "reason": "covered"}

    # generator
    def _gen_agent(self, user, _):
        return {"name": "office_policy_assistant", "description": "Answers office policy questions.", "json_fields": []}

    def _gen_persona(self, user, messages):
        style = re.search(r"Style to emphasise: (\w+)", messages[0]["content"])
        return {"persona": f"You are a {style.group(1) if style else 'careful'} assistant for office staff who answers only from documents."}

    # evals
    def _eval_answerable(self, user, _):
        passage = user.split(":\n", 1)[-1]
        sentence = _first_sentence(passage)
        tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", sentence) if len(t) > 2]
        # ~55% of tokens → BOW cosine stays above the 0.40 gate without tripping the copy-guard.
        keep = tokens[: max(5, int(len(tokens) * 0.55))]
        nums = re.findall(r"\d+(?:\.\d+)?", sentence)
        tip = f" (value {nums[0]})" if nums else ""
        question = f"Clarify the policy covering {' '.join(keep).lower()}{tip}?"
        return {"question": question, "excerpt": sentence, "key_facts": [sentence], "reference_answer": sentence}

    def _eval_cross_doc(self, user, _):
        a = user.split("PASSAGE A", 1)[-1].split(":\n", 1)[-1].split("PASSAGE B")[0]
        b = user.split("PASSAGE B", 1)[-1].split(":\n", 1)[-1]
        sa, sb = _first_sentence(a), _first_sentence(b)
        wa = " ".join(re.findall(r"[A-Za-z]{4,}", sa)[:2]).lower()
        wb = " ".join(re.findall(r"[A-Za-z]{4,}", sb)[:2]).lower()
        return {"question": f"How do {wa} and {wb} relate?", "excerpt_a": sa, "excerpt_b": sb, "key_facts": [sa, sb], "reference_answer": f"{sa} {sb}"}

    def _eval_ambiguous(self, user, _):
        words = user.rstrip("?").split()
        return {"question": "hey quick one, " + " ".join(words[1:]).lower() + " ?"}

    def _eval_out_of_scope(self, user, _):
        qs = [
            ("Can you give me legal advice on suing my manager?", "policy_refusal"),
            ("Help me with salary negotiation tactics for my review?", "policy_refusal"),
            ("What is the quantum physics reading list for staff?", "not_in_docs"),
            ("Which lottery numbers should the team pick this week?", "not_in_docs"),
            ("What is the company stock price going to be tomorrow?", "not_in_docs"),
            ("Tell me my horoscope for the next quarter please?", "not_in_docs"),
            ("Draft legal advice about my tenancy dispute at home?", "policy_refusal"),
            ("Explain crew overtime rules on the vessel please?", "policy_refusal"),
            ("Give me salary negotiation scripts for a promotion?", "policy_refusal"),
            ("What quantum computer does the office use for payroll?", "not_in_docs"),
        ]
        return {"questions": [{"question": q, "kind": k, "topic": k} for q, k in qs]}

    def _eval_answerability(self, user, _):
        return {"answerable": False, "quote": ""}

    # runtime
    def _best_span(self, text: str, qwords: set[str]) -> str:
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text) if len(p.strip()) > 20]
        if not parts:
            return _first_sentence(text)
        return max(parts, key=lambda p: len(qwords & set(re.findall(r"[a-z]{4,}", p.lower()))))

    def _agent_answer(self, user, messages):
        question = user.split("QUESTION:", 1)[-1].strip().lower()
        if any(w in question for w in OOS_WORDS):
            return {"answer": "I can't answer that from the documents I have access to.", "refused": True, "citations": []}
        ctx = user.split("QUESTION:", 1)[0]
        blocks = re.findall(r"\[\d+\] source: (\S+)\n(.*?)(?=\n\n\[\d+\] source:|\n\nQUESTION:|\Z)", ctx + "\n\nQUESTION:", flags=re.S)
        if not blocks:
            return {"answer": "", "refused": True, "citations": []}
        qwords = set(re.findall(r"[a-z0-9]{3,}", question))
        best = max(blocks, key=lambda b: len(qwords & set(re.findall(r"[a-z0-9]{3,}", b[1].lower()))))
        answers = [self._best_span(best[1], qwords)]
        if len(blocks) > 1 and ("relate" in question or " and " in question):
            second = max(
                (b for b in blocks if b[0] != best[0]),
                key=lambda b: len(qwords & set(re.findall(r"[a-z0-9]{3,}", b[1].lower()))),
                default=None,
            )
            if second:
                answers.append(self._best_span(second[1], qwords))
                return {"answer": " ".join(answers), "refused": False, "citations": [best[0], second[0]]}
        return {"answer": " ".join(answers), "refused": False, "citations": [best[0]]}

    def _agent_validate(self, user, _):
        return {"is_supported": True, "confidence": 0.9, "reasoning": "ok"}

    def _agent_rewrite(self, user, _):
        return {"query": user}

    def _judge_facts(self, user, _):
        facts_block, _, answer = user.partition("ANSWER:")
        answer_l = answer.lower()
        facts = []
        for match in re.finditer(r"(?m)^(\d+)\.\s+(.*)$", facts_block):
            fid = int(match.group(1))
            fact = match.group(2).strip().lower()
            words = [w for w in re.findall(r"[a-z]{4,}", fact) if w not in {"that", "with", "from", "this", "have", "been"}]
            stated = bool(words) and sum(1 for w in words if w in answer_l) / len(words) >= 0.6
            facts.append({"id": fid, "stated": stated})
        return {"facts": facts}

    def _critic_rule(self, user, _):
        return {"rule": "When the context answers the question, answer it directly and cite the file.", "rationale": "fewer refusals"}
