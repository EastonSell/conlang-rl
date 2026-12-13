"""Grad-OT reward shaping, after "Training Algorithmic Creativity with Policy-Gradient Optimal Transport"
(Helen Hui, https://gradient-compass-lab.lovable.app/).

Each rollout y becomes u(y): the gradient of its mean completion log-probability with respect to the top layers'
projection weights, CountSketched to `dim` numbers and normalized onto the unit sphere. Creative rollouts (here:
correct answers) and routine ones (everything else) are matched one-to-one by exact optimal transport under cosine
cost, the smaller set repeated to the size of the larger. The matched pairs give a direction v_OT from routine toward
creative, and each creative rollout gets the bonus lambda * clip(u(y) . v_OT, -0.5, 1) on top of its reward.
"""
from __future__ import annotations

import math

import torch
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def countsketch(tensors, dim: int = 512, seed: int = 0, chunk: int = 1 << 22) -> torch.Tensor:
    """A fixed random CountSketch of the tensors, concatenated: each entry is added to one of `dim` buckets with a
    random sign. Buckets and signs come from a generator seeded per chunk, so every call applies the same map without
    storing it, and inner products are preserved in expectation (Johnson-Lindenstrauss)."""
    device = tensors[0].device
    out = torch.zeros(dim, dtype=torch.float32, device=device)
    gen = torch.Generator(device=device)
    k = 0
    for t in tensors:
        flat = t.reshape(-1)
        for start in range(0, flat.numel(), chunk):
            part = flat[start:start + chunk].float()
            gen.manual_seed(seed * 1_000_003 + k)
            k += 1
            bucket = torch.randint(0, dim, (part.numel(),), generator=gen, device=device)
            sign = torch.randint(0, 2, (part.numel(),), generator=gen, device=device, dtype=torch.int8)
            out += torch.bincount(bucket, weights=part * (sign.float() * 2 - 1), minlength=dim)
    return out


def ot_direction(routine: torch.Tensor, creative: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Exact W1 matching under cosine cost, the smaller set repeated to size n; returns (v_OT, W1)."""
    m, k = len(routine), len(creative)
    n = max(m, k)
    r = routine[torch.arange(n) % m]
    c = creative[torch.arange(n) % k]
    cost = (1 - r @ c.T).double().numpy()
    rows, cols = linear_sum_assignment(cost)
    w1 = float(cost[rows, cols].mean())
    v = (c[torch.as_tensor(cols)] - r[torch.as_tensor(rows)]).sum(0)
    return v / v.norm().clamp_min(1e-12), w1


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def scores(sketches: torch.Tensor, creative: list[bool], lengths: list[int]) -> tuple[list[float], dict]:
    """OT scores s(y) = u(y) . v_OT for every rollout, and the step's diagnostics.

    sketches: (N, dim) unit vectors on the CPU. All scores are 0 when the step has no creative or no routine rollout.
    """
    n = len(creative)
    is_c = torch.tensor(creative, dtype=torch.bool)
    if is_c.all() or not is_c.any():
        return [0.0] * n, {}
    v, w1 = ot_direction(sketches[~is_c], sketches[is_c])
    s = (sketches @ v).tolist()
    pc = sketches[is_c]
    within = (pc @ pc.T)
    kc = len(pc)
    within_mean = float((within.sum() - within.diagonal().sum()) / (kc * (kc - 1))) if kc > 1 else 1.0
    across_mean = float((pc @ sketches[~is_c].T).mean())
    stats = {
        "ot_w1": round(w1, 5),
        "ot_dcos": round(within_mean - across_mean, 5),
        "ot_creative": int(is_c.sum()),
        "ot_routine": int((~is_c).sum()),
    }
    corr = _pearson([s[i] for i in range(n) if creative[i]], [lengths[i] for i in range(n) if creative[i]])
    if corr is not None:
        stats["ot_anti_length_corr"] = round(corr, 4)
    return s, stats
