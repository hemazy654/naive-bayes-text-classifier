"""Multinomial Naive Bayes text classifier — pure standard library.

Tokenises text, builds per-class word likelihoods with Laplace smoothing, and
classifies in log-space (so long messages don't underflow). No NumPy, no
scikit-learn — just the probability theory.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text: str):
    return _TOKEN.findall(text.lower())


class NaiveBayesClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha                       # Laplace smoothing strength
        self.log_prior = {}
        self.log_likelihood = defaultdict(dict)
        self.vocab = set()
        self.classes = []

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        class_docs = Counter(labels)
        total_docs = len(labels)

        word_counts = {c: Counter() for c in self.classes}
        class_tokens = defaultdict(int)
        for text, label in zip(texts, labels):
            toks = tokenize(text)
            word_counts[label].update(toks)
            class_tokens[label] += len(toks)
            self.vocab.update(toks)

        v = len(self.vocab)
        for c in self.classes:
            self.log_prior[c] = math.log(class_docs[c] / total_docs)
            denom = class_tokens[c] + self.alpha * v
            for word in self.vocab:
                count = word_counts[c][word]
                self.log_likelihood[c][word] = math.log((count + self.alpha) / denom)
        return self

    def _scores(self, text):
        toks = [t for t in tokenize(text) if t in self.vocab]
        scores = {}
        for c in self.classes:
            s = self.log_prior[c]
            for t in toks:
                s += self.log_likelihood[c][t]
            scores[c] = s
        return scores

    def predict(self, text):
        return max(self._scores(text).items(), key=lambda kv: kv[1])[0]

    def predict_proba(self, text):
        """Normalise log-scores into a probability distribution over classes."""
        scores = self._scores(text)
        m = max(scores.values())
        exp = {c: math.exp(s - m) for c, s in scores.items()}
        z = sum(exp.values())
        return {c: v / z for c, v in exp.items()}

    def evaluate(self, texts, labels):
        correct = sum(self.predict(t) == y for t, y in zip(texts, labels))
        return correct / len(labels)
