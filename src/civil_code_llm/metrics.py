"""Answer-quality metrics for grounded Civil Code QA.

These functions are ported from ``scripts/evaluate_rag.py`` in
https://github.com/0Xuser100/egyptian-civil-code-rag so that the fine-tuned
model is scored with exactly the same rules as the RAG baseline.

One metric is new here: ``false_abstention_rate``. A model that refuses every
question would score 100% abstention accuracy, so we also report how often it
refuses questions that *are* answerable from the context.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

ARTICLE_PATTERNS = (
    r"article\s*(\d+)",
    r"art\.\s*(\d+)",
    r"المادة\s*\(?\s*(\d+)",
    r"مادة\s*\(?\s*(\d+)",
)

ABSTENTION_PATTERNS = (
    "cannot be determined",
    "cannot determine",
    "not provided",
    "not available",
    "insufficient information",
    "cannot answer",
    "لا يمكن تحديد",
    "لا يمكن الإجابة",
    "لا يمكن معرفة",
    "غير كافية",
    "غير متوفرة",
    "لا تتضمن",
    "لا يحتوي",
    "لا تحتوي",
)


def normalize_text(text: str) -> str:
    text = text.lower().translate(ARABIC_DIGITS)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def extract_article_numbers(answer: str) -> list[int]:
    normalized = answer.translate(ARABIC_DIGITS)
    numbers: set[int] = set()
    for pattern in ARTICLE_PATTERNS:
        for match in re.findall(pattern, normalized, flags=re.IGNORECASE):
            numbers.add(int(match))
    return sorted(numbers)


def is_abstention(answer: str) -> bool:
    normalized = normalize_text(answer)
    return any(normalize_text(p) in normalized for p in ABSTENTION_PATTERNS)


def citation_correct(answer: str, expected_articles: Sequence[int]) -> bool:
    if not expected_articles:
        return True
    return bool(set(extract_article_numbers(answer)) & set(expected_articles))


def key_fact_matches(answer: str, key_facts: Iterable[str]) -> list[str]:
    normalized_answer = normalize_text(answer)
    return [fact for fact in key_facts if normalize_text(fact) in normalized_answer]


def answer_correctness_signal(answer: str, key_facts: Sequence[str], answerable: bool) -> float:
    if not answerable:
        return 1.0 if is_abstention(answer) else 0.0
    if not key_facts:
        return 0.0
    return len(key_fact_matches(answer, key_facts)) / len(key_facts)


def extract_numeric_facts(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text.translate(ARABIC_DIGITS)))


def unsupported_numbers(answer: str, context: str) -> list[str]:
    return sorted(extract_numeric_facts(answer) - extract_numeric_facts(context))


@dataclass(frozen=True)
class CaseResult:
    case_id: int
    answerable: bool
    answer: str
    latency_seconds: float
    citation_correct: bool
    correctness: float
    abstained: bool
    unsupported_numbers: tuple[str, ...]


def score_case(
    case: dict,
    answer: str,
    context: str,
    latency_seconds: float,
) -> CaseResult:
    return CaseResult(
        case_id=case["id"],
        answerable=case["answerable"],
        answer=answer,
        latency_seconds=latency_seconds,
        citation_correct=citation_correct(answer, case["expected_articles"]),
        correctness=answer_correctness_signal(answer, case["key_facts"], case["answerable"]),
        abstained=is_abstention(answer),
        unsupported_numbers=tuple(unsupported_numbers(answer, context)),
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(results: Sequence[CaseResult]) -> dict[str, float]:
    """Aggregate with the same denominators as the baseline report."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    return {
        "total_questions": len(results),
        "citation_accuracy": _mean([r.citation_correct for r in answerable]),
        "mean_answer_correctness_signal": _mean([r.correctness for r in answerable]),
        "abstention_accuracy": _mean([r.abstained for r in unanswerable]),
        "false_abstention_rate": _mean([r.abstained for r in answerable]),
        "unsupported_number_rate": _mean([bool(r.unsupported_numbers) for r in answerable]),
        "mean_latency_seconds": _mean([r.latency_seconds for r in results]),
    }
