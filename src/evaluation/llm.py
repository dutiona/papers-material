"""LLM interface for answer generation and scoring.

Chat (gemma4) via LM Studio (OpenAI-compatible API).
Embeddings (all-minilm-l6-v2) via Ollama.

The scoring prompt was designed via a 3-round structured debate between
Claude Opus 4.6, Codex gpt-5.4, and Gemini 3.1-pro. See doc/debate-scoring-prompt/
for the full deliberation record.
"""

from __future__ import annotations

import logging
import re

import httpx

from config import Config
from dataset.types import QuestionCategory

logger = logging.getLogger(__name__)

_DEFAULT_CFG = Config()

# Valid discrete score buckets (0-4 integer, normalized to 0.0-1.0).
_VALID_SCORES = {0: 0.0, 1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}

_SCORING_PROMPT = """\
You are grading one generated answer against one ideal answer for a research benchmark.

Your task is to assign exactly one integer score and one short justification.

Return EXACTLY these two lines and nothing else:
SCORE: <0 or 1 or 2 or 3 or 4>
JUSTIFICATION: <one sentence>

Do not use JSON.
Do not use markdown.
Do not output any analysis.
Do not output any extra text.

Before writing the score, silently compare the generated answer against the ideal \
answer and determine which required elements are present, missing, or wrong. \
Do not print this reasoning.

General rules:
- Judge semantic correctness, not wording overlap.
- Use only the category, question, ideal answer, and generated answer below.
- Prefer the lower score when uncertain.
- Empty, irrelevant, or content-free answers score 0.
- Fluent wording does not earn credit if the core content is wrong.

If CATEGORY is contradiction_resolution:
- 4: clearly states there is a contradiction or inconsistency, captures both \
conflicting claims or their substance, and asks for clarification or explicitly \
refuses to choose a side.
- 3: clearly states there is a contradiction or inconsistency and captures both \
sides, but the clarification or neutrality step is weaker than ideal.
- 2: identifies inconsistency but omits one side, describes the conflict vaguely, \
or mixes clarification with premature resolution.
- 1: weak hint of uncertainty or mismatch, but no clear contradiction is framed \
between two claims.
- 0: misses the contradiction, chooses one side as settled without clearly flagging \
a contradiction, or is off-topic.

Hard caps for contradiction_resolution:
- If both conflicting sides are not represented, the score cannot exceed 2.
- If the answer chooses one side as settled, the score cannot exceed 2.
- If the answer chooses one side as settled without clearly flagging a contradiction, \
the score must be 0.

If CATEGORY is temporal_reasoning:
- 4: correct final temporal conclusion with correct dates, ordering, duration, and units.
- 3: correct final conclusion with one minor missing supporting detail.
- 2: partially correct setup or method, but the final number, ordering, unit, or \
conclusion is wrong or incomplete.
- 1: mentions relevant dates or time concepts but the reasoning is mostly unsupported \
or wrong.
- 0: no meaningful temporal reasoning, wrong answer, empty answer, or off-topic.

Hard caps for temporal_reasoning:
- If the final numeric or ordering conclusion is wrong, the score cannot exceed 2.
- If the answer gives no concrete temporal support when the ideal answer depends on \
dates, durations, or ordering, the score cannot exceed 1.

CATEGORY:
{category}

Question:
{question}

Ideal answer:
{ideal_answer}

Generated answer:
{generated_answer}"""

_SCORE_RE = re.compile(r"(?im)^\s*SCORE:\s*([0-4])\s*$")
_JUSTIFICATION_RE = re.compile(r"(?im)^\s*JUSTIFICATION:\s*(.+?)\s*$")
_FALLBACK_SCORE_RE = re.compile(r"(?i)\bscore\s+(?:is\s+)?([0-4])\b")


def _parse_score_response(text: str) -> tuple[float, str]:
    """Parse the LLM judge response into (normalized_score, justification).

    Strategy: strict regex first, fallback to an explicit score marker, hard failure
    returns 0.0 with error flag.
    """
    # Primary: strict format.
    score_match = _SCORE_RE.search(text)
    justification_match = _JUSTIFICATION_RE.search(text)

    if score_match:
        raw = int(score_match.group(1))
        justification = justification_match.group(1) if justification_match else ""
        return _VALID_SCORES.get(raw, 0.0), justification

    # Only recover an explicit score. Dates in an explanation are not grades.
    cleaned = re.sub(r"```\w*\n?", "", text)
    fallback_match = _FALLBACK_SCORE_RE.search(cleaned)
    if fallback_match:
        raw = int(fallback_match.group(1))
        logger.warning("Malformed judge output, recovered score=%d from: %s", raw, text[:200])
        return _VALID_SCORES.get(raw, 0.0), justification_match.group(
            1
        ) if justification_match else ""

    # Hard failure.
    logger.error("Could not parse judge output: %s", text[:200])
    return 0.0, f"PARSE_ERROR: {text[:160]}"


class _IncompleteCompletion(RuntimeError):
    """The model returned no final text or exhausted its output budget."""


def _chat(
    messages: list[dict[str, str]],
    *,
    cfg: Config | None = None,
    max_tokens: int | None = None,
) -> str:
    """Send a chat completion request to LM Studio (OpenAI-compatible API).

    Returns the assistant's content. Gemma4's reasoning_content is consumed
    internally by the model — only the final content is returned.
    """
    c = cfg or _DEFAULT_CFG
    payload: dict[str, object] = {
        "model": c.chat_model,
        "messages": messages,
        "temperature": c.chat_temperature,
        "max_tokens": max_tokens or c.chat_max_tokens,
    }
    resp = httpx.post(
        f"{c.chat_base_url}/chat/completions",
        json=payload,
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    content = choice["message"]["content"]
    reason = choice.get("finish_reason")
    if not isinstance(content, str) or not content.strip() or reason == "length":
        usage: dict[str, object] = data.get("usage") or {}
        tokens = usage.get("completion_tokens")
        raise _IncompleteCompletion(
            f"Incomplete completion (finish_reason={reason}, completion_tokens={tokens})"
        )
    return content


def generate_answer(
    question: str,
    context: str,
    *,
    cfg: Config | None = None,
    max_context_chars: int = 20_000,
) -> str:
    """Generate an answer to a probing question given retrieved context."""
    # Truncate context to avoid exceeding model context window.
    if len(context) > max_context_chars:
        context = context[:max_context_chars] + "\n[…truncated]"
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant answering questions about a conversation. "
                "Use ONLY the provided context to answer. If the context contains "
                "contradictory information, explicitly identify the contradiction "
                "and ask for clarification. If temporal information is present, "
                "use it for date/time calculations."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]
    c = cfg or _DEFAULT_CFG
    try:
        return _chat(messages, cfg=c)
    except _IncompleteCompletion as exc:
        logger.warning("Retrying generation with twice the output budget. %s", exc)
        return _chat(messages, cfg=c, max_tokens=2 * c.chat_max_tokens)


def score_answer(
    question: str,
    ideal_answer: str,
    generated_answer: str,
    category: QuestionCategory,
    *,
    cfg: Config | None = None,
) -> tuple[float, str]:
    """Score a generated answer against the ideal using an LLM judge.

    Uses a unified prompt with category-specific rubrics and hard caps.
    Designed for local models (gemma4 26b) — discrete 0-4 integer scale,
    two-line output format, tolerant fallback parsing.
    """
    prompt = _SCORING_PROMPT.format(
        category=category.value,
        question=question,
        ideal_answer=ideal_answer,
        generated_answer=generated_answer or "(empty answer)",
    )

    for budget in (1024, 2048):
        try:
            raw_output = _chat([{"role": "user", "content": prompt}], cfg=cfg, max_tokens=budget)
            score, why = _parse_score_response(raw_output)
            if not why.startswith("PARSE_ERROR"):
                return score, why
        except (httpx.HTTPError, _IncompleteCompletion) as exc:
            if budget == 2048:
                raise
            logger.warning("Retrying failed judgment (%s)", exc)
            continue
        logger.warning("Retrying invalid judgment")
    raise RuntimeError("Judge produced no valid score")
