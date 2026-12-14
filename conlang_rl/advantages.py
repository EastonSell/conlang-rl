"""Group-relative advantages: one group is the samples of one puzzle."""
from __future__ import annotations

import statistics

from scipy.stats import norm, rankdata


def rank_advantages(rewards: list[float], double_best: bool = True) -> list[float]:
    """The Grad-OT writeup's scheme: A_i = Phi^-1((rank_i - 1/2) / G), ties sharing their average rank, and the
    group's single best sample (if one is strictly best) gets its advantage doubled. All-equal groups give zeros."""
    g = len(rewards)
    if g < 2 or max(rewards) == min(rewards):
        return [0.0] * g
    adv = [float(norm.ppf((r - 0.5) / g)) for r in rankdata(rewards, method="average")]
    best = max(rewards)
    if double_best and rewards.count(best) == 1:
        i = rewards.index(best)
        adv[i] *= 2
    return adv


def grpo_advantages(rewards: list[float]) -> list[float]:
    """Standard GRPO: (r - mean) / std within the group; all-equal groups give zeros."""
    g = len(rewards)
    if g < 2:
        return [0.0] * g
    sd = statistics.pstdev(rewards)
    if sd < 1e-8:
        return [0.0] * g
    mean = statistics.fmean(rewards)
    return [(r - mean) / sd for r in rewards]


def centered_advantages(rewards: list[float]) -> list[float]:
    """Raw stratum-centered shaping advantages: r - mean(r), preserving reward spread; all-equal groups give zeros."""
    g = len(rewards)
    if g < 2 or max(rewards) == min(rewards):
        return [0.0] * g
    mean = statistics.fmean(rewards)
    return [r - mean for r in rewards]


def advantages(rewards: list[float], kind: str) -> list[float]:
    if kind == "rank":
        return rank_advantages(rewards)
    if kind == "grpo":
        return grpo_advantages(rewards)
    if kind == "centered":
        return centered_advantages(rewards)
    raise ValueError(f"unknown advantage kind {kind!r}")


def split_advantages(correct_rewards: list[float], shaping_rewards: list[float], correct: list[bool],
                     kind: str, shaping_weight: float | None, shaping_kind: str | None = None) -> list[float]:
    """Compute correctness advantages and (within equal-correctness strata) shaping advantages: A = A_correct + w * A_shape.

    When shaping_weight is None, returns a single ranking on the total reward (correct + shaping).
    """
    if shaping_weight is None:
        return advantages([c + s for c, s in zip(correct_rewards, shaping_rewards)], kind)
    a_correct = advantages(correct_rewards, kind)
    if shaping_weight == 0.0:
        return a_correct
    sk = kind if shaping_kind is None else shaping_kind
    a_shape = [0.0] * len(correct_rewards)
    for flag in (True, False):
        idxs = [i for i, c in enumerate(correct) if bool(c) is flag]
        if len(idxs) >= 2:
            sub = advantages([shaping_rewards[i] for i in idxs], sk)
            for i, val in zip(idxs, sub):
                a_shape[i] = val
    return [ac + shaping_weight * ash for ac, ash in zip(a_correct, a_shape)]
