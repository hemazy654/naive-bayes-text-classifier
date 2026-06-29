from naivebayes import NaiveBayesClassifier


def _clf():
    texts = ["free money win prize", "win cash now free", "claim your prize free",
             "lunch tomorrow at noon", "see you at the meeting", "call me later tonight"]
    labels = ["spam", "spam", "spam", "ham", "ham", "ham"]
    return NaiveBayesClassifier().fit(texts, labels)


def test_classifies_obvious():
    clf = _clf()
    assert clf.predict("free prize win cash") == "spam"
    assert clf.predict("see you at lunch") == "ham"


def test_proba_sums_to_one():
    clf = _clf()
    p = clf.predict_proba("free lunch")
    assert abs(sum(p.values()) - 1.0) < 1e-9
