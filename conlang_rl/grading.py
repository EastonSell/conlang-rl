"""Grading as the Kaggle benchmark grades: the last <answer> in the reply that follows the reasoning."""
from __future__ import annotations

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


def grade(text: str, answers: list[str]) -> Grade:
    final = final_response(text)
    found = ANSWER.findall(final) if final is not None else []
    predicted = found[-1].strip() if found else None
    correct = predicted is not None and normalize(predicted) in {normalize(a) for a in answers}
    return Grade(correct=correct, answered=predicted is not None, closed=final is not None, predicted=predicted)
