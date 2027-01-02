"""Grading as the Kaggle benchmark grades: the last <answer> in the reply that follows the reasoning."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .conlang_gen import ANSWER, normalize


def final_response(text: str) -> str | None:
    """What a chat API returns as the reply: the text after the reasoning.

    None when the reasoning never closed (cut off at the token limit), which counts as no answer.
    """
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return None
    return text


@dataclass(frozen=True)
class Grade:
    correct: bool
    answered: bool  # an <answer> tag after the reasoning
    closed: bool  # the reasoning ended
    predicted: str | None


def grade(text: str, answers: list[str], same=normalize) -> Grade:
    """`same` brings an answer to the form in which it is compared; version two's puzzles need their own."""
    final = final_response(text)
    found = ANSWER.findall(final) if final is not None else []
    predicted = found[-1].strip() if found else None
    correct = predicted is not None and same(predicted) in {same(a) for a in answers}
    return Grade(correct=correct, answered=predicted is not None, closed=final is not None, predicted=predicted)


def _word_f1(pred: str, ref: str) -> float:
    p_toks, r_toks = pred.split(), ref.split()
    if not p_toks or not r_toks:
        return 1.0 if (not p_toks and not r_toks) else 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p_toks), common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def _char_similarity(pred: str, ref: str) -> float:
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    if len(pred) < len(ref):
        pred, ref = ref, pred
    prev = list(range(len(ref) + 1))
    for i, ca in enumerate(pred, 1):
        curr = [i]
        for j, cb in enumerate(ref, 1):
            curr.append(prev[j - 1] if ca == cb else 1 + min(prev[j], curr[j - 1], prev[j - 1]))
        prev = curr
    return 1.0 - prev[-1] / len(pred)


def similarity(predicted: str | None, answers: list[str], same=normalize) -> float:
    """Partial-credit similarity in [0, 1] on normalized text (mean of word F1 and normalized edit similarity)."""
    if predicted is None:
        return 0.0
    p = same(predicted)
    if not p:
        return 0.0
    best = 0.0
    for ans in answers:
        r = same(ans)
        if not r:
            continue
        score = 0.5 * _word_f1(p, r) + 0.5 * _char_similarity(p, r)
        if score > best:
            best = score
    return best
