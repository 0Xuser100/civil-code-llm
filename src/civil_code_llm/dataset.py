"""Build the supervised fine-tuning set.

Each example is a TRL *prompt-completion* record in conversational form::

    {"prompt": [system, user(context + question)], "completion": [assistant]}

so TRL computes the loss on the assistant answer only.

Two kinds of examples teach the two behaviours the baseline is weakest at
(citation accuracy and abstention):

* grounded: the gold article is hidden among distractor articles and the
  target answer cites only the gold article;
* abstention: the gold article is removed from the context (or the question is
  outside the Civil Code) and the target is a refusal.

Articles used by the evaluation set are held out entirely, so the evaluation
measures generalisation rather than memorisation.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from civil_code_llm.corpus import Article, build_messages

REFUSAL_AR = "لا يمكن تحديد الإجابة من المواد المتاحة."
REFUSAL_EN = "The answer cannot be determined from the provided articles."

# Out-of-scope questions for abstention training. They deliberately avoid the
# exact topics of the five unanswerable evaluation questions (theft penalty,
# murder sentence, income tax, gold price, court phone number).
OUT_OF_SCOPE_SEEDS = (
    "كم عدد أيام الإجازة السنوية للعامل في قانون العمل؟",
    "ما هي رسوم تجديد جواز السفر المصري؟",
    "What is the speed limit on Egyptian desert highways?",
    "How do I register a trademark in Egypt?",
    "ما هي إجراءات تأسيس شركة مساهمة؟",
    "What is the minimum wage in the private sector?",
    "ما هو موعد امتحانات الثانوية العامة؟",
    "Which court handles traffic violations?",
    "ما هي نسبة ضريبة القيمة المضافة؟",
    "What documents do I need to renew a driving licence?",
)

# A distractor provider takes (question, gold_article) and returns candidates.
DistractorFn = Callable[[str, Article], Sequence[Article]]

_ARABIC = re.compile(r"[؀-ۿ]")


def is_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(bool(_ARABIC.match(c)) for c in letters) / len(letters) > 0.5


def refusal_for(question: str) -> str:
    return REFUSAL_AR if is_arabic(question) else REFUSAL_EN


@dataclass(frozen=True)
class QAPair:
    question: str
    answer: str
    article: Article


def _example(question: str, context_articles: Sequence[Article], answer: str) -> dict:
    return {
        "prompt": build_messages(question, context_articles),
        "completion": [{"role": "assistant", "content": answer}],
    }


def random_distractors(
    pool: Sequence[Article],
    exclude: set[int],
    k: int,
    rng: random.Random,
) -> list[Article]:
    candidates = [a for a in pool if a.article_number not in exclude]
    return rng.sample(candidates, min(k, len(candidates)))


def grounded_example(
    pair: QAPair,
    distractors: Sequence[Article],
    rng: random.Random,
) -> dict:
    """Gold article at a random position among ``distractors``."""
    context = [a for a in distractors if a.article_number != pair.article.article_number]
    context.insert(rng.randrange(len(context) + 1), pair.article)
    return _example(pair.question, context, pair.answer)


def abstention_example(question: str, context_articles: Sequence[Article]) -> dict:
    return _example(question, context_articles, refusal_for(question))


def build_examples(
    pairs: Sequence[QAPair],
    pool: Sequence[Article],
    *,
    context_size: int = 5,
    abstention_ratio: float = 0.2,
    hard_negatives: DistractorFn | None = None,
    seed: int = 7,
) -> list[dict]:
    """Turn teacher QA pairs into a shuffled list of SFT examples.

    ``hard_negatives`` (usually a FAISS retriever) gives distractors that look
    relevant, which is what the model meets at inference time. Abstention
    contexts always use *random* articles so the answer is truly absent.
    """
    rng = random.Random(seed)
    examples: list[dict] = []

    for pair in pairs:
        gold = pair.article.article_number
        if hard_negatives is not None:
            distractors = [
                a for a in hard_negatives(pair.question, pair.article) if a.article_number != gold
            ][: context_size - 1]
        else:
            distractors = random_distractors(pool, {gold}, context_size - 1, rng)
        examples.append(grounded_example(pair, distractors, rng))

        if rng.random() < abstention_ratio:
            context = random_distractors(pool, {gold}, context_size, rng)
            examples.append(abstention_example(pair.question, context))

    for question in OUT_OF_SCOPE_SEEDS:
        examples.append(abstention_example(question, random_distractors(pool, set(), context_size, rng)))

    rng.shuffle(examples)
    return examples


def split_by_article(
    pairs: Sequence[QAPair],
    val_fraction: float,
    seed: int = 7,
) -> tuple[list[QAPair], list[QAPair]]:
    """Split so no article appears in both train and validation."""
    articles = sorted({p.article.article_number for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(articles)
    n_val = max(1, round(len(articles) * val_fraction)) if articles else 0
    val_articles = set(articles[:n_val])
    train = [p for p in pairs if p.article.article_number not in val_articles]
    val = [p for p in pairs if p.article.article_number in val_articles]
    return train, val
