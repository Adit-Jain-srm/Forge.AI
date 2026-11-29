from forgeai.textmatch import fact_supported, find_excerpt, numbers_in, span_recall, union_ranges

DOC = "Staff receive 10 paid sick days per year.\nAbsences of more than 2 consecutive\n working days require a medical certificate."


def test_find_excerpt_exact_whitespace_and_fuzzy():
    assert find_excerpt(DOC, "10 paid sick days per year") == (DOC.index("10 paid"), DOC.index("10 paid") + 26)
    span = find_excerpt(DOC, "Absences of more than 2 consecutive working days")
    assert span and DOC[span[0] : span[1]].startswith("Absences")
    fuzzy = find_excerpt(DOC, "Absences of more then 2 consecutive working days require a medical certificate")
    assert fuzzy is not None
    assert find_excerpt(DOC, "Employees get unlimited vacation every single year") is None


def test_span_recall_and_union():
    assert union_ranges([(0, 5), (3, 10), (20, 25)]) == [(0, 10), (20, 25)]
    assert span_recall([(10, 20)], [(0, 15)]) == 0.5
    assert span_recall([(10, 20)], [(30, 40)]) == 0.0
    assert span_recall([(10, 20)], [(5, 12), (12, 25)]) == 1.0


def test_numbers_are_normalised():
    assert numbers_in("USD 1,180.00 and 0.5 and 22 days") == {"1180", "0.5", "22"}


def test_fact_supported_requires_numbers_and_words():
    answer = "You get 10 paid sick days each year."
    assert fact_supported("10 paid sick days per year", answer)
    assert not fact_supported("12 paid sick days per year", answer)
    assert not fact_supported("medical certificate after two days", answer)
