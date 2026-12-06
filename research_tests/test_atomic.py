from research.evidence import sentences


def test_named_independent_clauses_and_scope():
    assert sentences("Paris is in France; Canberra is in Australia.") == ["Paris is in France","Canberra is in Australia."]
    for text in ["If Paris is in France; Canberra is in Australia.",
                 "It is false that Paris is in France; Canberra is in Australia.",
                 'Paris is called "home; Canberra is abroad".',
                 "Paris is in France; also in Europe."]:
        assert sentences(text) == [text]
