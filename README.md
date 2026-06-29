# Naive Bayes Text Classifier

A **multinomial Naive Bayes** spam filter written in **pure Python** — no NumPy,
no scikit-learn, no dependencies at all. Just the probability theory: Bayes'
rule, Laplace smoothing, and log-space inference.

## What it shows

- Tokenisation → vocabulary → per-class word likelihoods
- **Laplace (add-α) smoothing** so unseen words don't zero out a prediction
- **Log-space scoring** to avoid floating-point underflow on long messages
- Calibrated class probabilities via a log-sum-exp normalisation

## Run it

```bash
python classify.py                                 # train + held-out accuracy
python classify.py "free cash prize click now"     # classify one message
```

Example:

```
trained on 24 messages, vocab 196 words
held-out accuracy: 100.0%

  [SPAM 99%]  claim your free prize now
  [HAM  98%]  see you at lunch tomorrow
  [SPAM 97%]  urgent verify your account password
```

## Layout

```
naivebayes/classifier.py   NaiveBayesClassifier (fit / predict / predict_proba)
data/sms.csv               labelled spam/ham sample corpus (swap in your own)
classify.py                CLI: train, evaluate, or classify a message
tests/                     obvious cases classify correctly; probas sum to 1
```

Bring your own data by replacing `data/sms.csv` (columns: `label,text`).

## License

MIT
