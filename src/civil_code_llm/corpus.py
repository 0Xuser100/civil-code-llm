"""Load Civil Code articles and render them as model context."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# Same system prompt the RAG baseline was evaluated with
# (egyptian-civil-code-rag/scripts/evaluate_rag.py), so base and fine-tuned
# models are compared under identical instructions.
SYSTEM_PROMPT = """
You are a legal RAG assistant for the Egyptian Civil Code.

Answer ONLY from the provided context.

Rules:
1. Do not use outside knowledge.
2. Do not guess or invent facts.
3. Do not invent legal rules, penalties, dates, or numbers.
4. If the context does not contain enough information, clearly say that
   the answer cannot be determined from the provided articles.
5. If the answer is supported, mention the relevant Article number.
6. Keep the answer concise.
""".strip()

DEFAULT_CHUNKS_PATH = Path("../egyptian-civil-code-rag/data/processed/rag_chunks.json")


@dataclass(frozen=True)
class Article:
    article_number: int
    text_ar: str
    text_en: str


def load_articles(path: Path = DEFAULT_CHUNKS_PATH) -> list[Article]:
    """Read ``rag_chunks.json`` produced by the egyptian-civil-code-rag pipeline."""
    with Path(path).open(encoding="utf-8") as file:
        records = json.load(file)
    return [
        Article(
            article_number=int(record["article_number"]),
            text_ar=record.get("text_ar", ""),
            text_en=record.get("text_en", ""),
        )
        for record in records
    ]


def build_context(articles: Iterable[Article]) -> str:
    """Identical layout to the baseline's ``build_context``."""
    return "\n\n---\n\n".join(
        f"Article {a.article_number}\n\nArabic:\n{a.text_ar}\n\nEnglish:\n{a.text_en}" for a in articles
    )


def build_user_message(question: str, context: str) -> str:
    return f"Context:\n{context}\n\nQuestion:\n{question}"


def build_messages(question: str, articles: Sequence[Article]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, build_context(articles))},
    ]
