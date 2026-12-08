import pytest

from civil_code_llm.corpus import Article


@pytest.fixture
def articles() -> list[Article]:
    return [
        Article(44, "سن الرشد هي إحدى وعشرون سنة ميلادية كاملة.", "The age of majority is 21 full years."),
        Article(45, "يعتبر فاقدا للتمييز من لم يبلغ السابعة.", "A person under seven lacks discretion."),
        Article(100, "نص المادة مائة.", "Text of article one hundred."),
        Article(101, "نص المادة مائة وواحد.", "Text of article one hundred and one."),
        Article(102, "نص المادة مائة واثنين.", "Text of article one hundred and two."),
        Article(103, "نص المادة مائة وثلاثة.", "Text of article one hundred and three."),
        Article(104, "نص المادة مائة وأربعة.", "Text of article one hundred and four."),
        Article(105, "نص المادة مائة وخمسة.", "Text of article one hundred and five."),
    ]
