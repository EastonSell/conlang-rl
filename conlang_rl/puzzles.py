"""Puzzles: an endless stream of fresh training puzzles from the generator, and the benchmark's 240."""
from __future__ import annotations

import hashlib
import random

from . import conlang_gen as gen

MODES = ("grammar", "olympiad")
SCRIPTS = ("latin", "hebrew", "arabic")
DIRECTIONS = ("to_language", "to_english")
BUCKETS = tuple((m, s, d) for m in MODES for s in SCRIPTS for d in DIRECTIONS)
SCRIPT_SHARE = {"latin": 0.5, "hebrew": 0.25, "arabic": 0.25}  # as in the benchmark: 120 / 60 / 60 puzzles

BENCHMARK_REPO = "EastonS/conlang-translation-puzzles"
BENCHMARK_REVISION = "87abf8ca7c23e6f0133f7384c84ba24e01374a7e"
BENCHMARK_FILE = "data/test-00000-of-00001.parquet"
PER_CELL = {"latin": 30, "hebrew": 15, "arabic": 15}
SAMPLE_SALT = "conlang-kaggle-v1"
FRESH_SEED = 3 * 10**9  # past the published dataset, RL (from 10**9) and worked solutions (from 2 * 10**9)


def bucket_name(bucket) -> str:
    return "/".join(bucket)


def parse_bucket(name: str) -> tuple[str, str, str]:
    mode, script, direction = name.split("/")
    return mode, script, direction


class PuzzleStream:
    """Fresh puzzles from the generator, never of a test-split typology (the benchmark's), drawn by bucket.

    A bucket is (mode, script, direction). With adaptive=True a bucket's weight is its base share times
    p(1-p) + floor, where p is its recent pass rate: puzzles the model always or never solves give GRPO no
    signal, so the stream leans toward the ones it half-solves, and the floor keeps every bucket in play.
    """

    def __init__(self, first_seed: int = 10**9, adaptive: bool = True, floor: float = 0.05, ema: float = 0.2,
                 rng_seed: int = 0, mix: dict | None = None, prior: dict | None = None):
        self.next_seed = first_seed
        self.adaptive, self.floor, self.ema = adaptive, floor, ema
        self.base = dict(mix) if mix else {b: SCRIPT_SHARE[b[1]] / 4 for b in BUCKETS}
        # prior: a starting pass rate per bucket (e.g. the starting model's benchmark accuracy); None: unknown
        self.pass_rate: dict[tuple, float | None] = {b: (prior or {}).get(b) for b in self.base}
        self.rng = random.Random(rng_seed)
        self.skipped = 0  # seeds that gave no puzzle or a test-split typology

    def weights(self) -> dict[tuple, float]:
        out = {}
        for b, share in self.base.items():
            p = self.pass_rate[b]
            out[b] = share * ((0.25 if p is None else p * (1 - p)) + self.floor) if self.adaptive else share
        return out

    def build(self, bucket) -> dict:
        mode, script, direction = bucket
        while True:
            seed = self.next_seed
            self.next_seed += 1
            puzzle = gen.build_puzzle(seed, mode, direction, script)
            if puzzle is None or puzzle["split"] != "train":
                self.skipped += 1
                continue
            return {"puzzle_id": puzzle["id"], "seed": seed, "bucket": bucket, "prompt": puzzle["prompt"],
                    "answers": list(puzzle["answers"])}

    def sample(self, n: int) -> list[dict]:
        w = self.weights()
        buckets = list(w)
        chosen = self.rng.choices(buckets, weights=[w[b] for b in buckets], k=n)
        return [self.build(b) for b in chosen]

    def update(self, bucket, rate: float) -> None:
        p = self.pass_rate[bucket]
        self.pass_rate[bucket] = rate if p is None else (1 - self.ema) * p + self.ema * rate

    def state_dict(self) -> dict:
        version, state, gauss = self.rng.getstate()
        return {"next_seed": self.next_seed, "skipped": self.skipped, "rng": [version, list(state), gauss],
                "pass_rate": {bucket_name(b): p for b, p in self.pass_rate.items()}}

    def load_state_dict(self, s: dict) -> None:
        self.next_seed, self.skipped = s["next_seed"], s["skipped"]
        version, state, gauss = s["rng"]
        self.rng.setstate((version, tuple(state), gauss))
        self.pass_rate.update({parse_bucket(k): v for k, v in s["pass_rate"].items()})


class WidePuzzleStream(PuzzleStream):
    """The same stream over version two's languages and scripts (conlang_gen2), never of a held-out kind.

    The middle of a bucket is a kind of script, not one script: 90 scripts would leave too few puzzles in each
    bucket to know its pass rate. `length`, if given, counts a prompt's tokens, and longer ones than `room` are skipped.
    """

    def __init__(self, *args, length=None, room: int = 0, mix: dict | None = None, **options):
        from .conlang_gen2 import script_groups

        self.scripts = script_groups()
        self.length, self.room = length, room
        others = len(self.scripts) - 1
        mix = mix or {(m, kind, d): (0.4 if kind == "latin" else 0.6 / others) / 4 for m in MODES for kind in self.scripts for d in DIRECTIONS}
        super().__init__(*args, mix=mix, **options)

    def build(self, bucket) -> dict:
        from .conlang_gen2 import build_puzzle

        mode, kind, direction = bucket
        while True:
            seed = self.next_seed
            self.next_seed += 1
            puzzle = build_puzzle(seed, mode, direction, self.rng.choice(self.scripts[kind]))
            if puzzle is None or puzzle["split"] != "train" or self.length and self.length(puzzle["prompt"]) > self.room:
                self.skipped += 1
                continue
            return {"puzzle_id": puzzle["id"], "seed": seed, "bucket": bucket, "prompt": puzzle["prompt"], "answers": list(puzzle["answers"]),
                    "spaces": puzzle["spaces"] or direction == "to_english"}  # False: spaces in an answer mean nothing


def benchmark_puzzles() -> list[dict]:
    """The 240 puzzles of the Kaggle task, drawn from the dataset's test split exactly as the task draws them."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(BENCHMARK_REPO, BENCHMARK_FILE, repo_type="dataset", revision=BENCHMARK_REVISION)
    test = pd.read_parquet(path)
    rank = test["id"].map(lambda i: hashlib.sha256(f"{SAMPLE_SALT}:{i}".encode()).hexdigest())
    test = test.assign(_rank=rank).sort_values(["script", "mode", "direction", "_rank"])
    sample = pd.concat(cell.head(PER_CELL[script]) for (script, _, _), cell in test.groupby(["script", "mode", "direction"], sort=True))
    puzzles = [{"puzzle_id": r["id"], "script": r["script"], "mode": r["mode"], "direction": r["direction"],
                "prompt": r["prompt"], "answers": list(r["answers"]), "typology": r["typology"]}
               for r in sample.to_dict("records")]
    assert len(puzzles) == 240 and len({p["puzzle_id"] for p in puzzles}) == 240
    return puzzles


def fresh_puzzles(count: int = 240, first_seed: int = FRESH_SEED) -> list[dict]:
    """New puzzles with the benchmark's balance and its held-out kind of language, but none of its puzzles: for
    choosing between models without choosing on the benchmark. Training never draws these languages."""
    total = 4 * sum(PER_CELL.values())
    if count <= 0 or any(count * n % total for n in PER_CELL.values()):
        raise ValueError(f"{count} puzzles cannot keep the benchmark's balance; use a multiple of 16")
    out, seed = [], first_seed
    for mode, script, direction in BUCKETS:
        left = count * PER_CELL[script] // total
        while left:
            puzzle = gen.build_puzzle(seed, mode, direction, script)
            seed += 1
            if puzzle and puzzle["split"] == "test":
                out.append({"puzzle_id": puzzle["id"], "seed": puzzle["seed"], "script": script, "mode": mode,
                            "direction": direction, "prompt": puzzle["prompt"], "answers": list(puzzle["answers"])})
                left -= 1
    return out


def stratified_benchmark_sample(puzzles: list[dict], limit: int) -> list[dict]:
    """Select `limit` puzzles proportionally across (mode, script, direction) cells, preserving order within cells."""
    if limit <= 0 or limit >= len(puzzles):
        return list(puzzles)
    cells: dict[tuple, list[dict]] = {}
    for p in puzzles:
        key = (p.get("mode"), p.get("script"), p.get("direction"))
        cells.setdefault(key, []).append(p)
    keys = list(cells)
    total = len(puzzles)
    raw = {k: limit * len(cells[k]) / total for k in keys}
    if limit >= len(keys):
        counts = {k: min(len(cells[k]), max(1, int(raw[k]))) for k in keys}
    else:
        counts = {k: min(len(cells[k]), int(raw[k])) for k in keys}
    while sum(counts.values()) < limit:
        k = max((k for k in keys if counts[k] < len(cells[k])), key=lambda x: raw[x] - counts[x])
        counts[k] += 1
    while sum(counts.values()) > limit:
        k = min((k for k in keys if counts[k] > 1), key=lambda x: raw[x] - counts[x])
        counts[k] -= 1
    out: list[dict] = []
    for k in keys:
        out.extend(cells[k][: counts[k]])
    return out
