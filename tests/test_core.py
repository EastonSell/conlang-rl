import math

import pytest
import torch

from conlang_rl import conlang_gen as gen
from conlang_rl.advantages import advantages, centered_advantages, grpo_advantages, rank_advantages, split_advantages
from conlang_rl.grad_ot import countsketch, ot_direction, scores
from conlang_rl.grading import final_response, grade
from conlang_rl.puzzles import BUCKETS, PuzzleStream


# grading

def test_final_response_cases():
    assert final_response("<think>\nhm\n</think>\n\n<answer>x</answer>") == "\n\n<answer>x</answer>"
    assert final_response("<think>\nstill going") is None  # cut off: no answer
    assert final_response("<answer>x</answer>") == "<answer>x</answer>"  # no reasoning at all


def test_grade_uses_reply_after_reasoning():
    answers = ["The dogs sleep."]
    assert grade("<think><answer>The dogs sleep.</answer></think>no tag", answers).correct is False
    g = grade("<think>x</think><answer>wrong</answer> then <answer>the DOGS sleep</answer>", answers)
    assert g.correct and g.answered and g.closed and g.predicted == "the DOGS sleep"
    g = grade("<think>loop loop loop", answers)
    assert not g.correct and not g.answered and not g.closed


def test_grade_matches_generator_checker():
    p = gen.build_puzzle(10**9 + 7, "grammar", "to_english", "latin")
    reply = f"<answer>{p['answers'][0]}</answer>"
    assert gen.check(p, reply) == grade("<think>r</think>" + reply, p["answers"]).correct is True
    assert gen.check(p, "<answer>nope</answer>") == grade("<think>r</think><answer>nope</answer>", p["answers"]).correct is False


# puzzle stream

def test_stream_never_yields_test_typologies():
    s = PuzzleStream(first_seed=5_000_000, rng_seed=1)
    for p in s.sample(60):
        full = gen.build_puzzle(p["seed"], *p["bucket"][:1], p["bucket"][2], p["bucket"][1])
        assert full["split"] == "train" and full["id"] == p["puzzle_id"]
        key = ("free" if full["typology"]["free_order"] else full["typology"]["order"], full["typology"]["case"])
        assert key not in gen.HELD_OUT
    assert s.skipped > 0  # some seeds were test typologies and were skipped


def test_stream_is_deterministic_and_resumable():
    a, b = PuzzleStream(rng_seed=3), PuzzleStream(rng_seed=3)
    assert [p["puzzle_id"] for p in a.sample(5)] == [p["puzzle_id"] for p in b.sample(5)]
    c = PuzzleStream(rng_seed=99)
    c.load_state_dict(a.state_dict())
    assert [p["puzzle_id"] for p in a.sample(5)] == [p["puzzle_id"] for p in c.sample(5)]


def test_adaptive_weights_favor_half_solved():
    s = PuzzleStream()
    solved, half, never = BUCKETS[0], BUCKETS[1], BUCKETS[6]
    s.update(solved, 1.0)
    s.update(half, 0.5)
    s.update(never, 0.0)
    w = s.weights()
    assert w[half] > w[solved] and w[half] > w[never] and w[never] > 0  # the floor keeps it in play


# advantages

def test_rank_advantages():
    assert rank_advantages([0.0] * 8) == [0.0] * 8
    a = rank_advantages([1, 1, 0, 0, 0, 0, 0, 0])
    assert a[0] == a[1] > 0 > a[2] == a[7]  # tied correct answers share a rank; no single best, no doubling
    one = rank_advantages([0, 0, 1, 0])
    assert one[2] == pytest.approx(2 * 1.1503494, rel=1e-5)  # Phi^-1(3.5/4), doubled as the unique best


def test_grpo_advantages():
    a = grpo_advantages([1, 0, 0, 0])
    assert sum(a) == pytest.approx(0) and a[0] == pytest.approx(math.sqrt(3))
    assert grpo_advantages([0.5] * 4) == [0.0] * 4


def test_centered_advantages():
    assert centered_advantages([]) == []
    assert centered_advantages([0.4]) == [0.0]
    assert centered_advantages([0.3] * 8) == [0.0] * 8
    a = centered_advantages([0.4, 0.1, 0.1, 0.2])
    assert sum(a) == pytest.approx(0.0)
    assert a == pytest.approx([0.2, -0.1, -0.1, 0.0])
    assert advantages([0.4, 0.1, 0.1, 0.2], "centered") == pytest.approx(a)


# Grad-OT

def test_countsketch_is_fixed_and_keeps_angles():
    torch.manual_seed(0)
    x = [torch.randn(300, 700), torch.randn(5000)]
    y = [t + 0.3 * torch.randn_like(t) for t in x]
    sx, sy = countsketch(x, 512, seed=4), countsketch(y, 512, seed=4)
    assert torch.equal(sx, countsketch(x, 512, seed=4))
    true = torch.cat([t.flatten() for t in x]) @ torch.cat([t.flatten() for t in y]) / (
        torch.cat([t.flatten() for t in x]).norm() * torch.cat([t.flatten() for t in y]).norm())
    est = sx @ sy / (sx.norm() * sy.norm())
    assert abs(float(true - est)) < 0.05


def test_ot_direction_points_routine_to_creative():
    torch.manual_seed(0)
    a, b = torch.zeros(16), torch.zeros(16)
    a[0], b[1] = 1, 1
    routine = torch.nn.functional.normalize(a + 0.1 * torch.randn(29, 16), dim=1)
    creative = torch.nn.functional.normalize(b + 0.1 * torch.randn(3, 16), dim=1)
    v, w1 = ot_direction(routine, creative)
    want = torch.nn.functional.normalize(b - a, dim=0)
    assert float(v @ want) > 0.95 and 0.5 < w1 < 1.5


def test_scores_zero_without_both_kinds():
    sk = torch.nn.functional.normalize(torch.randn(6, 8), dim=1)
    assert scores(sk, [True] * 6, [10] * 6) == ([0.0] * 6, {})
    s, stats = scores(sk, [True, False, False, True, False, False], [5, 6, 7, 8, 9, 10])
    assert len(s) == 6 and {"ot_w1", "ot_dcos"} <= set(stats)


def test_benchmark_puzzles_are_all_held_out_typologies():
    """The 240 benchmark puzzles come from test-split typologies, which the training stream never draws."""
    pytest.importorskip("pandas")
    from conlang_rl.puzzles import benchmark_puzzles

    puzzles = benchmark_puzzles()
    assert len(puzzles) == 240
    for p in puzzles:
        t = p["typology"]
        assert ("free" if t["free_order"] else t["order"], t["case"]) in gen.HELD_OUT


def test_stratified_benchmark_sample():
    from conlang_rl.puzzles import BUCKETS, stratified_benchmark_sample

    synthetic = []
    idx = 0
    for m, s, d in BUCKETS:
        n_cell = 30 if s == "latin" else 15
        for _ in range(n_cell):
            synthetic.append({"puzzle_id": f"p{idx}", "mode": m, "script": s, "direction": d})
            idx += 1
    sub = stratified_benchmark_sample(synthetic, 64)
    assert len(sub) == 64
    assert len({p["puzzle_id"] for p in sub}) == 64
    cells = {(p["mode"], p["script"], p["direction"]) for p in sub}
    assert len(cells) == len(BUCKETS)
    assert sum(1 for p in sub if p["script"] == "latin") == 32
    assert sum(1 for p in sub if p["script"] == "hebrew") == 16
    assert sum(1 for p in sub if p["script"] == "arabic") == 16


@pytest.mark.parametrize("kind", ["rank", "grpo"])
def test_split_advantages_unset_matches_default(kind):
    import random

    rng = random.Random(42)
    for _ in range(20):
        corr = [rng.random() < 0.3 for _ in range(8)]
        rc = [1.0 + (rng.uniform(0.0, 0.25) if c else 0.0) if c else 0.0 for c in corr]
        rs = [rng.choice([0.0, -0.3, -0.5]) for _ in range(8)]
        got = split_advantages(rc, rs, corr, kind, None)
        want = advantages([c + s for c, s in zip(rc, rs)], kind)
        assert got == pytest.approx(want)


@pytest.mark.parametrize("kind", ["rank", "grpo"])
def test_split_advantages_zero_matches_correctness_only(kind):
    corr = [True, True, False, False, False, False, False, False]
    rc = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    rs = [0.0, -0.3, 0.0, 0.0, -0.3, -0.3, -0.5, -0.5]
    assert split_advantages(rc, rs, corr, kind, 0.0) == pytest.approx(advantages(rc, kind))
    assert split_advantages([0.0] * 8, rs, [False] * 8, kind, 0.0) == [0.0] * 8


@pytest.mark.parametrize("kind", ["rank", "grpo"])
def test_split_advantages_all_wrong_scales_linearly_with_weight(kind):
    rs = [0.0, 0.0, -0.3, -0.3, -0.3, -0.5, -0.5, -0.5]
    base = advantages(rs, kind)
    for w in (0.0, 0.1, 0.5, 1.0):
        got = split_advantages([0.0] * 8, rs, [False] * 8, kind, w)
        assert got == pytest.approx([w * a for a in base])


@pytest.mark.parametrize("kind", ["rank", "grpo"])
def test_split_advantages_shapes_within_equal_correctness(kind):
    from conlang_rl.grading import Grade
    from conlang_rl.train import reward_of, reward_parts

    outcomes = [
        (Grade(True, True, True, "a"), False),
        (Grade(True, True, True, "a"), True),
        (Grade(False, True, True, "b"), False),
        (Grade(False, True, True, "b"), True),
        (Grade(False, False, False, None), True),
    ]
    for g, forced in outcomes:
        rc, rs = reward_parts(g, -0.5, forced=forced, forced_penalty=0.3)
        assert rc + rs == pytest.approx(reward_of(g, -0.5, forced=forced, forced_penalty=0.3))

    corr = [True, True, False, False, False, False, False, False]
    rc = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    rs = [0.0, -0.3, 0.0, 0.0, -0.3, -0.3, -0.5, -0.5]
    adv = split_advantages(rc, rs, corr, kind, 0.1)
    assert adv[0] > adv[1] > adv[2] == adv[3] > adv[4] == adv[5] > adv[6] == adv[7]


@pytest.mark.parametrize("kind", ["rank", "grpo"])
def test_split_advantages_centered_shaping(kind):
    corr = [True, True, False, False, False, False, False, False]
    rc = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    rs = [0.0, -0.3, 0.4, 0.15, 0.15, 0.1, 0.1, 0.0]
    assert split_advantages(rc, rs, corr, kind, 0.5, None) == pytest.approx(split_advantages(rc, rs, corr, kind, 0.5, kind))

    # Low-spread olympiad all-wrong (sim in 0.05..0.25, C=0.5, w=2) produces small advantages (<= 0.15)
    oly_sims = [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05]
    oly_adv = split_advantages([0.0] * 8, [0.5 * s for s in oly_sims], [False] * 8, kind, 2.0, "centered")
    assert max(abs(a) for a in oly_adv) <= 0.15 + 1e-12
    assert sum(oly_adv) == pytest.approx(0.0)

    # Hebrew near-miss all-wrong: exact +0.4875 and -0.1125, strictly below 2/8 right answer's 1.150
    heb_sims = [0.8, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2]
    heb_adv = split_advantages([0.0] * 8, [0.5 * s for s in heb_sims], [False] * 8, kind, 2.0, "centered")
    assert heb_adv[0] == pytest.approx(0.4875)
    assert heb_adv[4] == pytest.approx(-0.1125)
    assert heb_adv[0] < rank_advantages([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])[0]
    assert sum(heb_adv) == pytest.approx(0.0)

    # Single-member stratum (1 right, 7 wrong): single right gets a_shape == 0.0, 7 wrong centered independently
    one_corr = [True] + [False] * 7
    one_rc = [1.0] + [0.0] * 7
    one_rs = [-0.3, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    one_adv = split_advantages(one_rc, one_rs, one_corr, kind, 2.0, "centered")
    base_rc = advantages(one_rc, kind)
    assert one_adv[0] == pytest.approx(base_rc[0])
    wrong_shape = centered_advantages(one_rs[1:])
    assert one_adv[1:] == pytest.approx([base_rc[1 + i] + 2.0 * wrong_shape[i] for i in range(7)])

    # Mixed 2 right (1 forced -0.3, 1 unforced 0.0) + 6 wrong: right stratum gets +-0.15 * w, wrong centered independently
    mix_corr = [True, True, False, False, False, False, False, False]
    mix_rc = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mix_rs = [-0.3, 0.0, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1]
    w = 1.5
    mix_adv = split_advantages(mix_rc, mix_rs, mix_corr, kind, w, "centered")
    mix_base = advantages(mix_rc, kind)
    assert mix_adv[0] == pytest.approx(mix_base[0] - 0.15 * w)
    assert mix_adv[1] == pytest.approx(mix_base[1] + 0.15 * w)
    mix_wrong_shape = centered_advantages(mix_rs[2:])
    assert mix_adv[2:] == pytest.approx([mix_base[2 + i] + w * mix_wrong_shape[i] for i in range(6)])

    # No-answer (r_shape = 0) sits below answered wrong answers by the wrong-stratum mean
    na_rs = [0.0, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
    na_adv = split_advantages([0.0] * 8, na_rs, [False] * 8, kind, 1.0, "centered")
    assert na_adv[0] == pytest.approx(-statistics_mean(na_rs))


def statistics_mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def test_similarity_and_partial_credit_rewards():
    from conlang_rl.grading import Grade, similarity
    from conlang_rl.train import reward_of, reward_parts

    assert similarity(None, ["a bird swam"]) == 0.0
    assert similarity("   ", ["a bird swam"]) == 0.0
    assert similarity("A BIRD SWAM.", ["a bird swam"]) == pytest.approx(1.0)
    assert similarity("nope", ["cat", "dog"]) < similarity("cats", ["cat", "dog"])
    # Word-order swap keeps word F1=1.0 but drops char similarity strictly below 1.0
    swap = similarity("the dog sees the cat", ["the cat sees the dog"])
    assert 0.5 < swap < 1.0
    # Inflection near-miss and 2-letter abjad words still get positive partial credit
    assert 0.2 < similarity("kalba nora", ["kalbu noru"]) < 0.8
    assert 0.1 < similarity("כד", ["כב"]) < 0.9

    right = Grade(True, True, True, "a bird swam")
    wrong = Grade(False, True, True, "a bird will swim")
    none = Grade(False, False, False, None)
    sim = similarity(wrong.predicted, ["a bird swam"])
    assert reward_parts(right, -0.5, partial_credit=0.5, sim=sim) == (1.0, 0.0)
    assert reward_parts(none, -0.5, partial_credit=0.5, sim=sim) == (0.0, -0.5)
    rc, rs = reward_parts(wrong, -0.5, forced=True, forced_penalty=0.3, partial_credit=0.5, sim=sim)
    assert rc == 0.0 and rs == pytest.approx(0.5 * sim - 0.3)
    assert reward_of(wrong, -0.5, forced=True, forced_penalty=0.3, partial_credit=0.5, sim=sim) == pytest.approx(rc + rs)
    assert reward_of(wrong, -0.5, partial_credit=0.0, sim=sim) == 0.0


def test_prior_leans_toward_solvable_buckets():
    from conlang_rl.train import DEFAULT_MODEL_PASS_RATE

    assert set(DEFAULT_MODEL_PASS_RATE) == set(BUCKETS)
    s = PuzzleStream(prior=DEFAULT_MODEL_PASS_RATE)
    w = s.weights()
    olympiad = sum(v for b, v in w.items() if b[0] == "olympiad") / sum(w.values())
    assert 0.1 < olympiad < 0.3  # down from about half, and never zero
    s.update(("grammar", "latin", "to_english"), 0.0)
    start = DEFAULT_MODEL_PASS_RATE[("grammar", "latin", "to_english")]
    assert 0.5 * start < s.pass_rate[("grammar", "latin", "to_english")] < start  # the prior is averaged with what is seen


def test_evaluate_adapter_reads_lora_rank(tmp_path):
    from conlang_rl.evaluate import _adapter_lora_rank

    assert _adapter_lora_rank(None, 32) == 32
    ad = tmp_path / "adapter"
    ad.mkdir()
    assert _adapter_lora_rank(str(ad), 32) == 32
    (ad / "adapter_config.json").write_text('{"r": 64}', encoding="utf-8")
    assert _adapter_lora_rank(str(ad), 32) == 64
    assert _adapter_lora_rank(str(ad), 128) == 128
    (ad / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    assert _adapter_lora_rank(str(ad), 32) == 32
    (ad / "adapter_config.json").write_text("{broken", encoding="utf-8")
    assert _adapter_lora_rank(str(ad), 32) == 32


def test_report_ignores_blank_lines_in_metrics(tmp_path, capsys):
    import json
    from conlang_rl import report

    run = tmp_path / "run_blank"
    run.mkdir()
    r1 = json.dumps({"step": 1, "pass_rate": 0.1, "cut_off": 0.2, "mean_tokens": 1000, "seconds": {"total": 60}})
    r2 = json.dumps({"step": 2, "pass_rate": 0.2, "cut_off": 0.1, "mean_tokens": 900, "seconds": {"total": 60}})
    (run / "metrics.jsonl").write_text(f"{r1}\n\n   \n{r2}\n\n", encoding="utf-8")

    report.main([str(run)])
    out = capsys.readouterr().out
    assert "2 steps" in out
