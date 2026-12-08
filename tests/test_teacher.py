import json
from types import SimpleNamespace

from civil_code_llm.teacher import generate_pairs, parse_pairs, validate_pair


def test_validate_pair_rules(articles):
    art = articles[0]
    assert validate_pair("ما هو سن الرشد؟", "سن الرشد 21 سنة (المادة 44).", art)
    assert not validate_pair("q", "21 years (Article 45).", art)  # wrong article
    assert not validate_pair("q", "21 years (Article 44, Article 45).", art)  # extra article
    assert not validate_pair("q", "18 years (Article 44).", art)  # number not in article
    assert not validate_pair("q", "The answer cannot be determined (Article 44).", art)


def test_parse_pairs_drops_invalid_and_bad_json(articles):
    art = articles[0]
    raw = json.dumps(
        {
            "pairs": [
                {"question": "What is the age of majority?", "answer": "21 full years (Article 44)."},
                {"question": "x", "answer": "no citation"},
                "not a dict",
            ]
        }
    )
    assert [p.question for p in parse_pairs(raw, art)] == ["What is the age of majority?"]
    assert parse_pairs("not json", art) == []


def test_generate_pairs_uses_json_mode(articles):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        content = json.dumps({"pairs": [{"question": "q?", "answer": "21 (Article 44)."}]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    pairs = generate_pairs(client, "teacher", articles[0], n=2)
    assert len(pairs) == 1
    assert seen["response_format"] == {"type": "json_object"}
    assert "Article 44" in seen["messages"][0]["content"]
