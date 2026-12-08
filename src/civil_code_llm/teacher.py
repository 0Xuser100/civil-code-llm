"""Generate question/answer pairs for an article with a stronger teacher model.

Any OpenAI-compatible endpoint works (OpenAI, Azure OpenAI, a larger model on
vLLM, ...). Every pair is checked before it is kept:

* the answer cites the gold article and no other article;
* every number in the answer appears in the article text;
* the answer is not a refusal.
"""

from __future__ import annotations

import json
from typing import Any

from civil_code_llm.corpus import Article
from civil_code_llm.dataset import QAPair
from civil_code_llm.metrics import extract_article_numbers, is_abstention, unsupported_numbers

TEACHER_PROMPT = """You write training data for a legal assistant that answers
questions about the Egyptian Civil Code using only the articles it is given.

Article {number}:
Arabic: {text_ar}
English: {text_en}

Write {n} different questions that this article alone fully answers.
Write {n_ar} in Arabic and the rest in English. Vary the wording: some formal,
some how a non-lawyer would ask.

For each question write a concise answer in the same language as the question.
The answer must:
- use only facts stated in the article;
- cite the article exactly once, as "المادة {number}" in Arabic answers or
  "Article {number}" in English answers;
- cite no other article.

Return JSON only: {{"pairs": [{{"question": "...", "answer": "..."}}]}}"""


def validate_pair(question: str, answer: str, article: Article) -> bool:
    if not question.strip() or not answer.strip():
        return False
    if is_abstention(answer):
        return False
    if extract_article_numbers(answer) != [article.article_number]:
        return False
    source = f"Article {article.article_number} {article.text_ar} {article.text_en}"
    return not unsupported_numbers(answer, source)


def parse_pairs(raw: str, article: Article) -> list[QAPair]:
    try:
        data: Any = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = data.get("pairs", []) if isinstance(data, dict) else []
    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if validate_pair(question, answer, article):
            pairs.append(QAPair(question=question, answer=answer, article=article))
    return pairs


def generate_pairs(client: Any, model: str, article: Article, n: int = 4) -> list[QAPair]:
    """Ask the teacher for ``n`` pairs; returns only the pairs that pass validation."""
    prompt = TEACHER_PROMPT.format(
        number=article.article_number,
        text_ar=article.text_ar or "(not available)",
        text_en=article.text_en or "(not available)",
        n=n,
        n_ar=(n + 1) // 2,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    return parse_pairs(response.choices[0].message.content or "", article)
