from civil_code_llm.metrics import (
    CaseResult,
    citation_correct,
    extract_article_numbers,
    is_abstention,
    score_case,
    summarize,
    unsupported_numbers,
)


def test_extracts_arabic_and_english_citations():
    assert extract_article_numbers("وفقا للمادة ٤٤ و Article 46") == [44, 46]
    assert extract_article_numbers("المادة (٤٤) ثم المادة 45 and article 46") == [44, 45, 46]


def test_abstention_detection_in_both_languages():
    assert is_abstention("لا يمكن تحديد الإجابة من المواد المتاحة.")
    assert is_abstention("The answer cannot be determined from the provided articles.")
    assert not is_abstention("سن الرشد 21 سنة (المادة 44).")


def test_citation_correct_ignores_unanswerable():
    assert citation_correct("anything", [])
    assert citation_correct("Article 44 says 21.", [44])
    assert not citation_correct("Article 45 says 21.", [44])


def test_unsupported_numbers():
    assert unsupported_numbers("21 سنة", "إحدى وعشرون 21") == []
    assert unsupported_numbers("18 years", "21 years") == ["18"]


def test_summary_reports_false_abstentions():
    answerable = {"id": 1, "answerable": True, "expected_articles": [44], "key_facts": ["21"]}
    unanswerable = {"id": 2, "answerable": False, "expected_articles": [], "key_facts": []}
    results = [
        score_case(answerable, "لا يمكن تحديد الإجابة.", "Article 44 ... 21", 1.0),
        score_case(unanswerable, "The answer cannot be determined.", "Article 100", 3.0),
    ]
    summary = summarize(results)
    assert summary["abstention_accuracy"] == 1.0
    assert summary["false_abstention_rate"] == 1.0
    assert summary["citation_accuracy"] == 0.0
    assert summary["mean_latency_seconds"] == 2.0
    assert isinstance(results[0], CaseResult)
