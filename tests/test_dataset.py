import random

from civil_code_llm.corpus import SYSTEM_PROMPT
from civil_code_llm.dataset import (
    OUT_OF_SCOPE_SEEDS,
    REFUSAL_AR,
    REFUSAL_EN,
    QAPair,
    build_examples,
    grounded_example,
    is_arabic,
    split_by_article,
)
from civil_code_llm.metrics import is_abstention


def test_refusals_count_as_abstentions():
    assert is_abstention(REFUSAL_AR)
    assert is_abstention(REFUSAL_EN)


def test_language_detection():
    assert is_arabic("ما هو سن الرشد؟")
    assert not is_arabic("What is the age of majority?")


def test_grounded_example_contains_gold_once(articles):
    pair = QAPair("ما هو سن الرشد؟", "إحدى وعشرون سنة (المادة 44).", articles[0])
    example = grounded_example(pair, articles[2:6], random.Random(0))
    prompt, completion = example["prompt"], example["completion"]
    assert prompt[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert prompt[1]["content"].count("Article 44\n") == 1
    assert prompt[1]["content"].count("Article ") == 5
    assert completion == [{"role": "assistant", "content": pair.answer}]


def test_build_examples_mixes_grounded_and_abstention(articles):
    pool = articles[2:]
    pairs = [QAPair(f"Question about {a.article_number}?", f"Article {a.article_number}.", a) for a in pool]
    examples = build_examples(pairs, pool, abstention_ratio=1.0, context_size=3, seed=1)
    refusals = [e for e in examples if e["completion"][0]["content"] in (REFUSAL_AR, REFUSAL_EN)]
    assert len(examples) == 2 * len(pairs) + len(OUT_OF_SCOPE_SEEDS)
    assert len(refusals) == len(pairs) + len(OUT_OF_SCOPE_SEEDS)
    # In abstention examples built from a real question, the gold article is absent.
    for e in refusals:
        question = e["prompt"][1]["content"].rsplit("Question:\n", 1)[1]
        if question.startswith("Question about "):
            gold = question.removeprefix("Question about ").rstrip("?")
            assert f"Article {gold}\n" not in e["prompt"][1]["content"]


def test_hard_negatives_are_used_and_gold_not_duplicated(articles):
    pool = articles[2:]
    pair = QAPair("q?", "Article 100.", pool[0])
    calls = []

    def hard(question, gold):
        calls.append(question)
        return [gold, *pool[1:4]]  # retriever returns the gold article too

    [example] = [
        e
        for e in build_examples([pair], pool, abstention_ratio=0.0, hard_negatives=hard)
        if e["completion"][0]["content"] == "Article 100."
    ]
    assert calls == ["q?"]
    assert example["prompt"][1]["content"].count("Article 100\n") == 1


def test_split_has_no_article_overlap(articles):
    pairs = [QAPair(f"q{i}", "a", a) for i, a in enumerate(articles) for _ in range(2)]
    train, val = split_by_article(pairs, 0.25)
    assert val and train
    assert not {p.article.article_number for p in train} & {p.article.article_number for p in val}
