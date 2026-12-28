import warnings

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
_SMOOTH = SmoothingFunction().method1


def tokens(text, lang="en"):
    if lang == "zh":
        return [c for c in text if not c.isspace()]
    return nltk.word_tokenize(text.lower())


class _CharTokenizer:
    def tokenize(self, text):
        return [c for c in text if not c.isspace()]


def corpus_bleus(preds, refs, lang="en"):
    rt = [[tokens(r, lang)] for r in refs]
    pt = [tokens(p, lang) for p in preds]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        def bleu(w):
            return 100 * corpus_bleu(rt, pt, weights=w, smoothing_function=_SMOOTH)
        return {"bleu1": bleu((1, 0, 0, 0)), "bleu2": bleu((.5, .5, 0, 0)),
                "bleu3": bleu((1 / 3,) * 3 + (0,)), "bleu4": bleu((.25,) * 4)}


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(preds, refs, lang="en"):
    metrics = corpus_bleus(preds, refs, lang)
    if lang == "zh":
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False, tokenizer=_CharTokenizer())
        ref_tokens = [_CharTokenizer().tokenize(t) for t in refs]
        pred_tokens = [_CharTokenizer().tokenize(p) for p in preds]
    else:
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
        ref_tokens = [t.split() for t in refs]
        pred_tokens = [p.split() for p in preds]
    r = [scorer.score(t, p)["rouge1"] for t, p in zip(refs, preds)]
    metrics["rouge1_p"] = 100 * float(np.mean([x.precision for x in r]))
    metrics["rouge1_r"] = 100 * float(np.mean([x.recall for x in r]))
    metrics["rouge1_f"] = 100 * float(np.mean([x.fmeasure for x in r]))
    edits = sum(edit_distance(a, b) for a, b in zip(ref_tokens, pred_tokens))
    metrics["error_rate"] = 100 * edits / sum(len(a) for a in ref_tokens)
    metrics["n"] = len(preds)
    return metrics
