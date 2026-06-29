"""Train the Naive Bayes spam filter and classify messages.

    python classify.py                              # train + show held-out accuracy
    python classify.py "free cash prize click now"  # classify a single message
"""
import csv
import sys
from pathlib import Path

from naivebayes import NaiveBayesClassifier

DATA = Path(__file__).parent / "data" / "sms.csv"


def load():
    with open(DATA, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def train_test_split(texts, labels, test_frac=0.25, seed=0):
    import random
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    cut = int(len(idx) * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    return ([texts[i] for i in tr], [labels[i] for i in tr],
            [texts[i] for i in te], [labels[i] for i in te])


def main():
    texts, labels = load()

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        clf = NaiveBayesClassifier().fit(texts, labels)
        proba = clf.predict_proba(message)
        verdict = clf.predict(message)
        print(f"message : {message}")
        print(f"verdict : {verdict.upper()}  "
              f"({proba[verdict]:.1%} confidence)")
        return

    Xtr, ytr, Xte, yte = train_test_split(texts, labels)
    clf = NaiveBayesClassifier().fit(Xtr, ytr)
    print(f"trained on {len(Xtr)} messages, vocab {len(clf.vocab)} words")
    print(f"held-out accuracy: {clf.evaluate(Xte, yte):.1%}\n")

    for sample in ["claim your free prize now", "see you at lunch tomorrow",
                   "urgent verify your account password"]:
        p = clf.predict_proba(sample)
        v = clf.predict(sample)
        print(f"  [{v.upper():4s} {p[v]:.0%}]  {sample}")


if __name__ == "__main__":
    main()
