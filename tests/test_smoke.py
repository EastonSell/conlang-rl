"""Two RL steps end to end on the CPU with a tiny random Qwen3 and transformers sampling (no GPU, no vLLM)."""
import json
import random
import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("tiny")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    config = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=5,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    torch.manual_seed(0)
    Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


@pytest.mark.parametrize("method", ["grpo", "grad-ot"])
def test_two_steps(tiny_model, tmp_path, monkeypatch, method):
    from conlang_rl import train
    from conlang_rl.grading import Grade

    rng = random.Random(0)

    def fake_grade(text, answers):  # a random model never solves a puzzle: mark some answers right to exercise the update
        c = rng.random() < 0.4
        return Grade(correct=c, answered=c or rng.random() < 0.5, closed=True, predicted="x")

    monkeypatch.setattr(train, "grade_sample", fake_grade)
    out = tmp_path / "run"

    def run(steps):
        train.main(["--model", str(tiny_model), "--out", str(out), "--method", method, "--engine", "hf", "--device", "cpu",
                    "--steps", str(steps), "--puzzles-per-step", "3", "--group-size", "4", "--max-new-tokens", "12",
                    "--answer-tokens", "5", "--save-every", "2", "--ot-layers", "2"])
        return [json.loads(l) for l in open(out / "metrics.jsonl")]

    metrics = run(2)
    assert [m["step"] for m in metrics] == [1, 2]
    assert all(m["stepped"] for m in metrics)
    assert all(m["forced"] > 0 for m in metrics)  # a random model never closes its reasoning in 12 tokens
    if method == "grad-ot":
        assert all("ot_w1" in m for m in metrics)
    assert (out / "checkpoints" / "step_2" / "adapter" / "adapter_model.safetensors").exists()
    assert [m["step"] for m in run(3)] == [1, 2, 3]  # resumes from the step-2 checkpoint


def test_a_step_on_version_two_puzzles(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import grade

    asked = []

    def answer_some(text, answers, **compare):  # every other reply is right, graded as the trainer would grade it
        asked.append(compare["same"].keywords["spaces"])
        return grade(f"</think><answer>{answers[0]}</answer>" if len(asked) % 2 else text, answers, **compare)

    monkeypatch.setattr(train, "grade_sample", answer_some)
    out = tmp_path / "run"
    train.main(["--model", str(tiny_model), "--out", str(out), "--generator", "v2", "--max-prompt-tokens", "3000", "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "4", "--group-size", "2", "--max-new-tokens", "6", "--answer-tokens", "0", "--no-sampler-guard"])
    step = json.loads(open(out / "metrics.jsonl", encoding="utf-8").readline())
    assert len(asked) == 8 and step["pass_rate"] == 0.5 and step["stepped"]
    assert all(name.count("/") == 2 for name in step["by_bucket"])


def test_policy_update_moves_toward_positive_advantage(tiny_model):
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, lr=1e-2, warmup_steps=1, sketch_layers=2)
    ids = torch.tensor(pol.chat_ids("hello") + [11, 22, 33, 44])
    n = len(ids) - 4
    with torch.no_grad():
        before = pol.completion_logprobs(ids, n).sum().item()
    for _ in range(3):
        pol.update([(ids, n, 1.0)])
    with torch.no_grad():
        after = pol.completion_logprobs(ids, n).sum().item()
    assert after > before
    u = pol.sketch(ids, n, dim=64)
    assert u.shape == (64,) and abs(float(u.norm()) - 1) < 1e-5


def test_masked_tokens_are_not_trained(tiny_model):
    """Masking the last k completion tokens gives the loss of the completion without them (attention is causal)."""
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, lr=0.0, warmup_steps=1, sketch_layers=2)
    ids = torch.tensor(pol.chat_ids("hello") + [11, 22, 33, 44, 55, 66])
    n = len(ids) - 6
    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    masked = pol.update([(ids, n, 1.0, mask)])["pg_loss"]
    short = pol.update([(ids[:-3], n, 1.0)])["pg_loss"]
    assert abs(masked - short) < 1e-5
    assert pol.update([(ids, n, 1.0, torch.ones(6))])["pg_loss"] == pytest.approx(pol.update([(ids, n, 1.0)])["pg_loss"], abs=1e-6)


def test_forced_answer_follows_cut_off_reasoning():
    from conlang_rl.rollout import FORCE_TEXT, Engine

    class Fake(Engine):
        def __init__(self):
            self.calls = []

        def _sample(self, prompts, n, temperature, top_p, max_tokens, top_k=0):
            self.calls.append((prompts, n, max_tokens))
            if len(self.calls) == 1:  # first pass: one answer finishes, one runs out of tokens
                return [[([1, 2], "<think>a</think><answer>x</answer>", "stop"), ([3, 4, 5], "<think>still going", "length")]]
            return [[([9], "<answer>y</answer>", "stop")]]

    eng = Fake()
    [[done, cut]] = eng.generate([[7, 7]], 2, 1.0, 1.0, 3, force_ids=[100, 101], answer_tokens=8)
    assert eng.calls[1] == ([[7, 7, 3, 4, 5, 100, 101]], 1, 8)
    assert not done.forced and done.train_mask() is None
    assert cut.forced and cut.completion_ids == [3, 4, 5, 100, 101, 9]
    assert cut.text == "<think>still going" + FORCE_TEXT + "<answer>y</answer>"
    assert cut.train_mask().tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 1.0]


def test_reward_order():
    from conlang_rl.grading import Grade
    from conlang_rl.train import reward_of

    right, wrong, none = (Grade(c, a, True, "x") for c, a in ((True, True), (False, True), (False, False)))
    order = [reward_of(right, -0.5), reward_of(right, -0.5, True, 0.3), reward_of(wrong, -0.5), reward_of(wrong, -0.5, True, 0.3),
             reward_of(none, -0.5, True, 0.3)]
    assert order == sorted(order, reverse=True) and order[-1] == -0.5


def test_logprobs_follow_the_sampling_temperature(tiny_model):
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2, temperature=0.6)
    ids = torch.tensor(pol.chat_ids("hello") + [11, 22, 33])
    n = len(ids) - 3
    with torch.no_grad():
        got = pol.completion_logprobs(ids, n)
        logits = pol.model(input_ids=ids[None]).logits[0, n - 1:-1].float()
    want = (logits / 0.6).log_softmax(-1).gather(-1, ids[n:, None]).squeeze(-1)
    assert torch.allclose(got, want, atol=1e-4)


def test_looping_answer_is_forced_too():
    from conlang_rl.rollout import Engine

    class Fake(Engine):
        def _sample(self, prompts, n, temperature, top_p, max_tokens, top_k=0):
            if n == 2:
                return [[([1], "<think>a a a", "repetition"), ([2], "<think>done</think><answer>x</answer>", "stop")]]
            return [[([9], "<answer>y</answer>", "stop")]]

    [[looped, done]] = Fake().generate([[7]], 2, 1.0, 1.0, 3, force_ids=[100], answer_tokens=4)
    assert looped.forced and looped.finish_reason == "repetition" and not done.forced


def test_cuda_tools_for_jit(tmp_path, monkeypatch):
    import sys

    from conlang_rl import rollout

    site = tmp_path / "site"
    (site / "nvidia" / "cu13" / "bin").mkdir(parents=True)
    (site / "nvidia" / "cu13" / "bin" / "nvcc").write_text("")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "ninja").write_text("")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "nothing"), str(site)])
    monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
    (site / "nvidia" / "cu13" / "lib").mkdir()
    (site / "nvidia" / "cu13" / "lib" / "libcudart.so.13").write_text("")
    driver = tmp_path / "wsl" / "libcuda.so.1"
    driver.parent.mkdir()
    driver.write_text("")
    monkeypatch.setattr(rollout, "LIBCUDA", (str(tmp_path / "missing.so"), str(driver)))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("LIBRARY_PATH", raising=False)
    env = rollout.cuda_tools_for_jit()
    assert env["CUDA_HOME"] == str(site / "nvidia" / "cu13")
    assert env["PATH"].split(":")[0] == str(venv_bin)
    links = tmp_path / "cache" / "conlang-rl" / "cuda-links"
    assert env["LIBRARY_PATH"] == str(links)
    assert (links / "libcudart.so").resolve() == (site / "nvidia" / "cu13" / "lib" / "libcudart.so.13").resolve()
    assert (links / "libcuda.so").resolve() == driver.resolve()
    rollout.cuda_tools_for_jit()  # a second call reuses the links


def test_sketch_with_mask_ignores_masked_tokens(tiny_model):
    """The sketch with the last tokens masked equals the sketch of the completion without them (attention is causal)."""
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2)
    ids = torch.tensor(pol.chat_ids("hello") + [11, 22, 33, 44, 55])
    n = len(ids) - 5
    masked = pol.sketch(ids, n, dim=64, mask=torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64))
    short = pol.sketch(ids[:-2], n, dim=64)
    assert torch.allclose(masked, short, atol=1e-5)


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill(SIGINT) aborts Windows test process")
def test_atomic_checkpoint_and_graceful_stop(tiny_model, tmp_path, monkeypatch):
    import os
    import signal
    from conlang_rl import train
    from conlang_rl.grading import Grade

    out = tmp_path / "stop_run"
    sent = {"sig": False}
    prev = signal.getsignal(signal.SIGINT)

    def fake_grade(text, answers):
        if not sent["sig"]:
            sent["sig"] = True
            os.kill(os.getpid(), signal.SIGINT)
        return Grade(correct=True, answered=True, closed=True, predicted="x")

    monkeypatch.setattr(train, "grade_sample", fake_grade)
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl")]
    assert [m["step"] for m in metrics] == [1]
    assert (out / "checkpoints" / "step_1" / "state.json").exists()
    assert not list((out / "checkpoints").glob(".tmp_step_*"))
    assert signal.getsignal(signal.SIGINT) is prev


def test_run_lock_blocks_live_pid(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train

    out = tmp_path / "locked_run"
    (out / "adapters" / "step_1").mkdir(parents=True)
    (out / ".train.lock").write_text("999999", encoding="utf-8")
    monkeypatch.setattr(train, "_pid_is_alive", lambda pid: pid == 999999)
    with pytest.raises(SystemExit, match="already using"):
        train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu", "--steps", "1"])
    assert (out / "adapters" / "step_1").exists()


def test_save_checkpoint_atomic_overwrite_and_no_resume(tiny_model, tmp_path):
    from conlang_rl import train
    from conlang_rl.policy import Policy
    from conlang_rl.puzzles import PuzzleStream

    out = tmp_path / "ckpt_run"
    (out / "checkpoints").mkdir(parents=True)
    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2)
    stream = PuzzleStream()
    train.save_checkpoint(out, 2, pol, stream, keep_checkpoints=0)
    train.save_checkpoint(out, 2, pol, stream, keep_checkpoints=0)
    assert (out / "checkpoints" / "step_2" / "state.json").exists()
    assert not list((out / "checkpoints").glob(".tmp_step_*"))
    assert not list((out / "checkpoints").glob(".old_step_*"))

    (out / "checkpoints" / "step_50").mkdir(parents=True)
    (out / "checkpoints" / "step_50" / "state.json").write_text(json.dumps({"step": 50}), encoding="utf-8")
    (out / "metrics.jsonl").write_text(json.dumps({"step": 50}) + "\n", encoding="utf-8")
    (out / "samples.jsonl").write_text(json.dumps({"step": 50}) + "\n", encoding="utf-8")
    (out / "eval").mkdir(parents=True)
    (out / "eval" / "step_50.json").write_text("{}")
    (out / "eval_inline").mkdir(parents=True)
    (out / "eval_inline" / "step_50.json").write_text("{}")
    (out / "adapters" / "step_50").mkdir(parents=True)

    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "1", "--no-resume", "--no-sampler-guard", "--ot-layers", "2"])
    assert not (out / "checkpoints" / "step_50").exists()
    prev_dirs = list(out.glob("previous-*"))
    assert len(prev_dirs) == 1
    prev = prev_dirs[0]
    assert (prev / "checkpoints" / "step_50" / "state.json").exists()
    assert json.loads((prev / "metrics.jsonl").read_text().strip()) == {"step": 50}
    assert (prev / "samples.jsonl").exists()
    assert (prev / "eval" / "step_50.json").exists()
    assert (prev / "eval_inline" / "step_50.json").exists()
    assert (prev / "adapters" / "step_50").exists()

    new_metrics = [json.loads(l) for l in open(out / "metrics.jsonl", encoding="utf-8")]
    assert [m["step"] for m in new_metrics] == [1]
    assert (out / "checkpoints" / "step_1" / "state.json").exists()


def test_stop_saves_last_completed_step_if_generate_fails(tiny_model, tmp_path, monkeypatch):
    import signal
    from conlang_rl import train
    from conlang_rl.rollout import HFEngine

    out = tmp_path / "pg_stop"
    orig_generate = HFEngine.generate
    calls = {"n": 0}

    def flaky_generate(self, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            raise RuntimeError("vllm child exited")
        return orig_generate(self, *a, **kw)

    monkeypatch.setattr(HFEngine, "generate", flaky_generate)
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    ck = out / "checkpoints" / "step_1" / "state.json"
    assert ck.exists()
    state = json.loads(ck.read_text())
    assert state["step"] == 1
    assert not (out / ".train.lock").exists()


@pytest.mark.parametrize("temperature", [1.0, 0.6])
def test_chunk_logprobs_matches_log_softmax_gather(temperature):
    from conlang_rl.policy import _chunk_logprobs

    torch.manual_seed(0)
    h1 = torch.randn(7, 16, requires_grad=True)
    w1 = torch.randn(50, 16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 50, (7,))

    got = _chunk_logprobs(h1, w1, targets, temperature=temperature)
    logits = torch.nn.functional.linear(h2, w2).float() / temperature
    want = logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
    assert torch.allclose(got, want, atol=1e-5)

    got.sum().backward()
    want.sum().backward()
    assert torch.allclose(h1.grad, h2.grad, atol=1e-4)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-4)


def test_sketch_without_checkpointing_matches_baseline(tiny_model):
    from conlang_rl.policy import Policy

    pol_gc = Policy(str(tiny_model), "cpu", torch.float32, grad_checkpointing=True, sketch_layers=2)
    pol_nogc = Policy(str(tiny_model), "cpu", torch.float32, grad_checkpointing=False, sketch_layers=2)
    ids = torch.tensor(pol_gc.chat_ids("hello") + [11, 22, 33, 44, 55, 66])
    n = len(ids) - 6
    u_gc = pol_gc.sketch(ids, n, dim=64, seed=3)
    u_nogc = pol_nogc.sketch(ids, n, dim=64, seed=3)
    assert float(u_gc @ u_nogc) > 0.9999
    assert pol_gc.decoder.gradient_checkpointing is True

    mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    u_masked = pol_gc.sketch(ids, n, dim=64, seed=7, mask=mask)
    u_short = pol_gc.sketch(ids[:-3], n, dim=64, seed=7)
    assert float(u_masked @ u_short) > 0.9999


def test_inline_eval(tiny_model, tmp_path, monkeypatch):
    import os
    import signal
    import sys
    from conlang_rl import train
    from conlang_rl.grading import Grade

    assert train.parse_args(["--out", "x"]).eval_limit == 64

    fake_bench = [
        {"puzzle_id": "b1", "mode": "grammar", "script": "latin", "direction": "to_english", "prompt": "p1", "answers": ["a1"]},
        {"puzzle_id": "b2", "mode": "olympiad", "script": "hebrew", "direction": "to_language", "prompt": "p2", "answers": ["a2"]},
    ]
    monkeypatch.setattr(train, "load_eval_puzzles", lambda limit: fake_bench)
    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade(correct=True, answered=True, closed=True, predicted=ans[0]))

    out = tmp_path / "run_eval"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--eval-every", "1", "--eval-limit", "2", "--eval-max-tokens", "6", "--ot-layers", "2"])
    assert not (out / "eval").exists()
    assert (out / "eval_inline" / "step_0.json").exists()
    assert (out / "eval_inline" / "step_1.json").exists()
    s1 = json.loads((out / "eval_inline" / "step_1.json").read_text())
    assert s1["accuracy"] == 1.0 and s1["puzzles"] == 2 and s1["inline"] is True
    assert s1["max_tokens"] == 6 and s1["kv_cache_dtype"] == "hf"

    # Exception inside inline eval must not abort training
    from conlang_rl.rollout import HFEngine
    monkeypatch.setattr(HFEngine, "generate_eval", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    out2 = tmp_path / "run_eval_err"
    train.main(["--model", str(tiny_model), "--out", str(out2), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--eval-every", "1", "--eval-limit", "2", "--eval-max-tokens", "6", "--ot-layers", "2"])
    assert (out2 / "checkpoints" / "step_1" / "state.json").exists()

    # SIGINT during inline eval after step 1 saves checkpoint even with --save-every 10
    if sys.platform != "win32":
        def sig_eval(self, *a, **kw):
            os.kill(os.getpid(), signal.SIGINT)
            raise RuntimeError("interrupted eval")

        monkeypatch.setattr(HFEngine, "generate_eval", sig_eval)
        out3 = tmp_path / "run_eval_sig"
        (out3 / "eval_inline").mkdir(parents=True)
        (out3 / "eval_inline" / "step_0.json").write_text("{}")  # skip step-0 eval so SIGINT hits on step 1
        train.main(["--model", str(tiny_model), "--out", str(out3), "--engine", "hf", "--device", "cpu",
                    "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                    "--answer-tokens", "0", "--save-every", "10", "--eval-every", "1", "--eval-limit", "2",
                    "--eval-max-tokens", "6", "--ot-layers", "2"])
        assert (out3 / "checkpoints" / "step_1" / "state.json").exists()


def test_no_grad_checkpointing_flag():
    from conlang_rl.train import parse_args

    assert parse_args(["--out", "x"]).no_grad_checkpointing is False
    assert parse_args(["--out", "x", "--no-grad-checkpointing"]).no_grad_checkpointing is True
    assert parse_args(["--out", "x"]).hf_batch_size == 8


def test_hf_engine_eos_guards_unk_and_list_eos():
    from types import SimpleNamespace
    from conlang_rl.rollout import HFEngine

    class FakeTok:
        eos_token_id = [2, 99]
        unk_token_id = 0
        pad_token_id = None

        def get_vocab(self):
            return {"<unk>": 0, "</s>": 2}  # no <|im_end|>

        def convert_tokens_to_ids(self, tok):
            return 0  # would return unk_token_id if called unguarded

    fake_model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 107]))
    eng = HFEngine(SimpleNamespace(tok=FakeTok(), model=fake_model))
    eos, pad = eng._eos_and_pad()
    assert eos == {2, 99, 107} and pad == 2


def test_hf_batched_left_padded_generation(tiny_model):
    from conlang_rl.policy import Policy
    from conlang_rl.rollout import HFEngine

    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2)
    eng = HFEngine(pol, batch_size=2)
    p1 = pol.chat_ids("short")
    p2 = pol.chat_ids("a much longer prompt for left padding across batches")
    groups = eng.generate([p1, p2], n=2, temperature=0.8, top_p=0.95, max_tokens=6, top_k=10)
    assert len(groups) == 2 and all(len(g) == 2 for g in groups)
    groups_greedy = eng.generate([p1, p2], n=1, temperature=0.0, top_p=1.0, max_tokens=4)
    assert len(groups_greedy) == 2 and all(len(g) == 1 for g in groups_greedy)


def test_no_thinking_and_template_fallback(tiny_model, tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    from conlang_rl import train
    from conlang_rl.policy import Policy, _find_decoder_and_layers

    pol_off = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2, enable_thinking=False)
    ids_off = pol_off.chat_ids("hello")
    text_off = pol_off.tok.decode(ids_off, skip_special_tokens=False)
    assert "<think>" in text_off and "</think>" in text_off

    orig_apply = pol_off.tok.apply_chat_template

    def strict_template(msgs, **kwargs):
        if "enable_thinking" in kwargs:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return orig_apply(msgs, **kwargs)

    pol_off.tok.apply_chat_template = strict_template
    assert len(pol_off.chat_ids("hello")) > 0

    mm_like = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=["l0", "l1"])),
        lm_head=SimpleNamespace(bias=None),
    )
    dec, layers, head = _find_decoder_and_layers(mm_like)
    assert dec is mm_like.language_model.model and layers == ["l0", "l1"] and head is mm_like.lm_head

    biased = SimpleNamespace(model=SimpleNamespace(layers=["l0"]), lm_head=SimpleNamespace(bias=torch.zeros(4)))
    with pytest.raises(ValueError, match="biased lm_head"):
        _find_decoder_and_layers(biased)

    softcapped = SimpleNamespace(
        model=SimpleNamespace(layers=["l0"]),
        lm_head=SimpleNamespace(bias=None),
        config=SimpleNamespace(final_logit_softcapping=30.0),
    )
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        _find_decoder_and_layers(softcapped)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in ("bitsandbytes", "vllm") else None)
    with pytest.raises(SystemExit, match="vllm-quantization"):
        train.main(["--out", str(tmp_path / "q4"), "--device", "cpu", "--engine", "vllm", "--load-in-4bit"])


def test_clipped_multi_epoch_update(tiny_model):
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, lr=5e-3, warmup_steps=1, sketch_layers=2)
    ids1 = torch.tensor(pol.chat_ids("hello") + [11, 22, 33, 44])
    ids2 = torch.tensor(pol.chat_ids("world") + [15, 25, 35, 45])
    n1, n2 = len(ids1) - 4, len(ids2) - 4
    with torch.no_grad():
        before = pol.completion_logprobs(ids1, n1).sum().item()
    stats = pol.update([(ids1, n1, 1.0), (ids2, n2, -0.5)], kl_coef=0.01, ppo_epochs=2, mini_batches=2)
    with torch.no_grad():
        after = pol.completion_logprobs(ids1, n1).sum().item()
    assert stats["stepped"]
    assert {"clip_frac", "approx_kl", "mean_nll"} <= set(stats)
    assert after > before

    pol0 = Policy(str(tiny_model), "cpu", torch.float32, lr=0.0, warmup_steps=1, sketch_layers=2)
    ids = torch.tensor(pol0.chat_ids("hello") + [11, 22, 33, 44, 55, 66])
    n = len(ids) - 6
    nll_masked = pol0.update([(ids, n, 1.0, torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))])["mean_nll"]
    nll_short = pol0.update([(ids[:-3], n, 1.0)])["mean_nll"]
    assert abs(nll_masked - nll_short) < 1e-4


def test_shaping_weight_and_correct_mixed_groups(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade

    assert train.parse_args(["--out", "x"]).shaping_weight is None

    rng = random.Random(1)

    def fake_grade(text, answers):
        c = rng.random() < 0.4
        return Grade(correct=c, answered=c or rng.random() < 0.5, closed=True, predicted="x")

    monkeypatch.setattr(train, "grade_sample", fake_grade)
    out = tmp_path / "sw_run"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "3", "--group-size", "4", "--max-new-tokens", "6",
                "--answer-tokens", "4", "--shaping-weight", "0.1", "--ot-layers", "2"])
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl", encoding="utf-8")]
    assert len(metrics) == 1
    m = metrics[0]
    assert "correct_mixed_groups" in m
    assert 0 <= m["correct_mixed_groups"] <= m["informative_groups"] <= m["groups"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_grad_checkpointing_parity_fp32_and_bf16(tiny_model, dtype):
    from conlang_rl.policy import Policy

    torch.manual_seed(123)
    p_on = Policy(str(tiny_model), "cpu", dtype, grad_checkpointing=True, sketch_layers=2, temperature=0.6)
    torch.manual_seed(123)
    p_off = Policy(str(tiny_model), "cpu", dtype, grad_checkpointing=False, sketch_layers=2, temperature=0.6)
    for a, b in zip(p_on.params, p_off.params):
        b.data.copy_(a.data)

    prompt = p_on.chat_ids("Translate this sentence. " * 6)
    comp = torch.randint(10, 1000, (200,)).tolist()
    ids = torch.tensor(prompt + comp)
    n = len(prompt)
    lp_on = p_on.completion_logprobs(ids, n)
    lp_off = p_off.completion_logprobs(ids, n)
    assert torch.allclose(lp_on, lp_off, atol=1e-5)


def test_no_grad_checkpointing_memory_guard():
    from types import SimpleNamespace
    from conlang_rl.policy import estimate_uncheckpointed_activation_gib
    from conlang_rl.train import _check_uncheckpointed_vram

    cfg = SimpleNamespace(num_hidden_layers=28, hidden_size=2048, intermediate_size=6144)
    est = estimate_uncheckpointed_activation_gib(cfg, 4000, torch.bfloat16)
    assert 10.0 <= est <= 13.5
    with pytest.raises(SystemExit, match="--no-grad-checkpointing needs an estimated"):
        _check_uncheckpointed_vram(cfg, 4000, torch.bfloat16, int(10.0 * 2**30))
    _check_uncheckpointed_vram(cfg, 4000, torch.bfloat16, int(16.0 * 2**30))


def test_non_finite_loss_stops_run_preserving_last_checkpoint(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade
    from conlang_rl.policy import Policy

    rng = random.Random(2)
    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade(rng.random() < 0.5, True, True, "x"))

    orig_lp = Policy.completion_logprobs
    calls = {"n": 0}

    def nan_on_step2(self, ids, n_prompt):
        out = orig_lp(self, ids, n_prompt)
        calls["n"] += 1
        if calls["n"] >= 10:  # step 1 has 8 items max; step 2 triggers NaN
            return out * float("nan")
        return out

    monkeypatch.setattr(Policy, "completion_logprobs", nan_on_step2)
    out = tmp_path / "nan_run"
    with pytest.raises(SystemExit, match="Stopping at step 2: non-finite loss"):
        train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                    "--steps", "3", "--puzzles-per-step", "2", "--group-size", "4", "--max-new-tokens", "6",
                    "--answer-tokens", "0", "--save-every", "1", "--ot-layers", "2"])
    assert (out / "checkpoints" / "step_1" / "state.json").exists()
    assert not (out / "checkpoints" / "step_2").exists()
    assert not (out / ".train.lock").exists()


def test_dead_engine_watcher_unblocks_blocked_generate():
    import queue
    import threading
    import time
    from types import SimpleNamespace
    from conlang_rl.rollout import EngineDeadError, _watch_dead_engine

    client = SimpleNamespace(outputs_queue=queue.Queue(), resources=SimpleNamespace(engine_dead=False))

    def kill_engine():
        client.resources.engine_dead = True

    timer = threading.Timer(0.1, kill_engine)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(EngineDeadError, match="engine core exited unexpectedly"):
            with _watch_dead_engine(client, poll=0.05):
                item = client.outputs_queue.get(timeout=5.0)
                if isinstance(item, Exception):
                    raise item
        assert time.monotonic() - t0 < 2.0
    finally:
        timer.cancel()


def test_dead_engine_during_generate_saves_last_completed_step(tiny_model, tmp_path, monkeypatch):
    import signal
    from conlang_rl import train
    from conlang_rl.rollout import EngineDeadError, HFEngine

    orig_generate = HFEngine.generate

    # (a) Dead engine after user stop_requested -> saves step 1 and exits cleanly (returns normally)
    calls_a = {"n": 0}

    def stop_then_dead(self, *a, **kw):
        calls_a["n"] += 1
        if calls_a["n"] == 2:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            raise EngineDeadError("vLLM engine core exited unexpectedly")
        return orig_generate(self, *a, **kw)

    monkeypatch.setattr(HFEngine, "generate", stop_then_dead)
    out_a = tmp_path / "dead_stop"
    train.main(["--model", str(tiny_model), "--out", str(out_a), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_a / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_a / ".train.lock").exists()

    # (b) Unexpected dead engine without stop_requested -> saves step 1 and exits non-zero (SystemExit)
    calls_b = {"n": 0}

    def unexpected_dead(self, *a, **kw):
        calls_b["n"] += 1
        if calls_b["n"] == 2:
            raise EngineDeadError("vLLM engine core exited unexpectedly")
        return orig_generate(self, *a, **kw)

    monkeypatch.setattr(HFEngine, "generate", unexpected_dead)
    out_b = tmp_path / "dead_crash"
    with pytest.raises(SystemExit, match="vLLM engine died"):
        train.main(["--model", str(tiny_model), "--out", str(out_b), "--engine", "hf", "--device", "cpu",
                    "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                    "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_b / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_b / ".train.lock").exists()

    # (c) Unrelated RuntimeError mentioning "engine core" is NOT swallowed as EngineDeadError
    def unrelated_err(self, *a, **kw):
        raise RuntimeError("unrelated engine core string")

    monkeypatch.setattr(HFEngine, "generate", unrelated_err)
    with pytest.raises(RuntimeError, match="unrelated engine core string"):
        train.main(["--model", str(tiny_model), "--out", str(tmp_path / "unrelated"), "--engine", "hf", "--device", "cpu",
                    "--steps", "1", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                    "--answer-tokens", "0", "--ot-layers", "2"])


def test_dead_engine_watcher_unblocks_blocked_utility_and_precheck():
    from concurrent.futures import Future
    import threading
    import time
    from types import SimpleNamespace
    from conlang_rl.rollout import EngineDeadError, _watch_dead_engine

    already_dead = SimpleNamespace(outputs_queue=None, utility_results={}, resources=SimpleNamespace(engine_dead=True))
    with pytest.raises(EngineDeadError, match="already dead"):
        with _watch_dead_engine(already_dead, poll=0.05):
            pass

    fut: Future = Future()
    client = SimpleNamespace(outputs_queue=None, utility_results={123: fut}, resources=SimpleNamespace(engine_dead=False))

    def kill_engine():
        client.resources.engine_dead = True

    timer = threading.Timer(0.1, kill_engine)
    timer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(EngineDeadError, match="engine core exited unexpectedly"):
            with _watch_dead_engine(client, poll=0.05):
                fut.result(timeout=5.0)
        assert time.monotonic() - t0 < 2.0
    finally:
        timer.cancel()


def test_vllm_aborted_outputs_and_shutdown_utilities_raise_engine_dead():
    from types import SimpleNamespace
    from conlang_rl.rollout import EngineDeadError, VLLMEngine

    def _fake_vllm(generate_fn, *, sleep_fn=None, wake_fn=None, dead=False):
        eng = object.__new__(VLLMEngine)
        client = SimpleNamespace(outputs_queue=None, utility_results={}, resources=SimpleNamespace(engine_dead=dead))
        eng.llm = SimpleNamespace(
            generate=generate_fn,
            sleep=sleep_fn or (lambda **kw: None),
            wake_up=wake_fn or (lambda: None),
            llm_engine=SimpleNamespace(engine_core=client),
        )
        eng.sleep_enabled = True
        eng.asleep = False
        eng.lora = None
        eng.loop_check = None
        return eng, client

    aborted = [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2], text="partial", finish_reason="abort")])]
    eng, _ = _fake_vllm(lambda *a, **kw: aborted)
    try:
        import vllm  # noqa: F401
    except ImportError:
        pass
    else:
        with pytest.raises(EngineDeadError, match="aborted"):
            eng._sample([[1, 2, 3]], n=1, temperature=0.6, top_p=0.95, max_tokens=8)
        with pytest.raises(EngineDeadError, match="aborted"):
            eng.generate_eval([[1, 2, 3]], temperature=0.6, top_p=0.95, top_k=20, max_tokens=8)

    eng_sleep, _ = _fake_vllm(lambda *a, **kw: [], sleep_fn=lambda **kw: (_ for _ in ()).throw(Exception("Server shutting down")))
    with pytest.raises(EngineDeadError, match="shutting down"):
        eng_sleep.sleep()

    eng_wake, client_wake = _fake_vllm(lambda *a, **kw: [])
    eng_wake.asleep = True
    client_wake.resources.engine_dead = True
    with pytest.raises(EngineDeadError, match="already dead"):
        eng_wake.wake()


def test_stop_and_dead_engine_during_sleep_save_last_completed_step(tiny_model, tmp_path, monkeypatch):
    import signal
    from conlang_rl import train
    from conlang_rl.rollout import EngineDeadError, HFEngine

    orig_sleep = HFEngine.sleep

    # (a) First SIGINT during generate, then EngineDeadError in sleep() (Test 1.1) -> saves step 1, exits cleanly
    calls_a = {"n": 0}

    def sleep_dead_after_sigint(self):
        calls_a["n"] += 1
        if calls_a["n"] == 2:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            raise EngineDeadError("Server shutting down")
        return orig_sleep(self)

    monkeypatch.setattr(HFEngine, "sleep", sleep_dead_after_sigint)
    out_a = tmp_path / "sleep_dead_sigint"
    train.main(["--model", str(tiny_model), "--out", str(out_a), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_a / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_a / ".train.lock").exists()

    # (b) Second Ctrl+C KeyboardInterrupt arriving inside sleep() (Test 1.2) -> saves step 1, exits cleanly
    calls_b = {"n": 0}

    def sleep_second_ctrlc(self):
        calls_b["n"] += 1
        if calls_b["n"] == 2:
            sig_fn = signal.getsignal(signal.SIGINT)
            sig_fn(signal.SIGINT, None)
            sig_fn(signal.SIGINT, None)
        return orig_sleep(self)

    monkeypatch.setattr(HFEngine, "sleep", sleep_second_ctrlc)
    out_b = tmp_path / "sleep_double_ctrlc"
    train.main(["--model", str(tiny_model), "--out", str(out_b), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_b / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_b / ".train.lock").exists()

    # (c) Unexpected EngineDeadError inside sleep() without stop_requested -> saves step 1, raises SystemExit
    calls_c = {"n": 0}

    def sleep_unexpected_dead(self):
        calls_c["n"] += 1
        if calls_c["n"] == 2:
            raise EngineDeadError("vLLM engine core exited unexpectedly")
        return orig_sleep(self)

    monkeypatch.setattr(HFEngine, "sleep", sleep_unexpected_dead)
    out_c = tmp_path / "sleep_unexpected_dead"
    with pytest.raises(SystemExit, match="vLLM engine died"):
        train.main(["--model", str(tiny_model), "--out", str(out_c), "--engine", "hf", "--device", "cpu",
                    "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                    "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_c / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_c / ".train.lock").exists()


def test_partial_credit_and_bucket_floor(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade

    defaults = train.parse_args(["--out", "x"])
    assert defaults.partial_credit == 0.0 and defaults.bucket_floor == 0.05

    for bad in ("1.0", "-0.1"):
        with pytest.raises(SystemExit, match="--partial-credit"):
            train.main(["--out", str(tmp_path / "bad_pc"), "--partial-credit", bad])

    preds = ["a bird will swim", "a dog runs", "completely wrong", "a bird swim"]
    idx = {"i": 0}

    def fake_grade(text, answers):
        p = preds[idx["i"] % len(preds)]
        idx["i"] += 1
        return Grade(correct=False, answered=True, closed=True, predicted=p)

    monkeypatch.setattr(train, "grade_sample", fake_grade)
    out = tmp_path / "pc_run"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "2", "--group-size", "4", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--partial-credit", "0.5", "--shaping-weight", "0.15",
                "--bucket-floor", "0.02", "--ot-layers", "2"])
    m = json.loads((out / "metrics.jsonl").read_text().strip())
    assert m["mean_partial_credit"] is not None and m["mean_partial_credit"] > 0.0
    assert m["correct_mixed_groups"] == 0 and m["informative_groups"] == 2


def test_shaping_advantage_cli_and_smoke(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade

    assert train.parse_args(["--out", "x"]).shaping_advantage is None

    with pytest.raises(SystemExit, match="--shaping-advantage requires --shaping-weight"):
        train.main(["--out", str(tmp_path / "bad_sa"), "--shaping-advantage", "centered"])

    preds = ["a bird will swim", "a dog runs", "completely wrong", "a bird swim"]
    idx = {"i": 0}

    def fake_grade(text, answers):
        p = preds[idx["i"] % len(preds)]
        idx["i"] += 1
        return Grade(correct=False, answered=True, closed=True, predicted=p)

    monkeypatch.setattr(train, "grade_sample", fake_grade)
    out = tmp_path / "sa_run"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "1", "--puzzles-per-step", "2", "--group-size", "4", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--partial-credit", "0.5", "--shaping-weight", "1.5",
                "--shaping-advantage", "centered", "--ot-layers", "2"])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["shaping_advantage"] == "centered"
    m = json.loads((out / "metrics.jsonl").read_text().strip())
    assert m["informative_groups"] == 2 and m["correct_mixed_groups"] == 0


def test_minibatch_pg_loss_and_kl_not_inflated(tiny_model):
    from conlang_rl.policy import Policy

    torch.manual_seed(0)
    pol_ep = Policy(str(tiny_model), "cpu", torch.float32, lr=0.0, sketch_layers=2)
    with torch.no_grad():
        for n, p in pol_ep.model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)  # non-zero adapter so KL > 0
    pol_mb = Policy(str(tiny_model), "cpu", torch.float32, lr=0.0, sketch_layers=2)
    pol_mb.model.load_state_dict(pol_ep.model.state_dict())

    ids1 = torch.tensor(pol_ep.chat_ids("p1") + [11, 22, 33, 44])
    ids2 = torch.tensor(pol_ep.chat_ids("p2") + [55, 66, 77, 88])
    n1, n2 = len(ids1) - 4, len(ids2) - 4
    items = [(ids1, n1, 1.0, None), (ids2, n2, 1.0, None)]

    out_ep = pol_ep.update(items, kl_coef=0.1, ppo_epochs=2, mini_batches=1)
    out_mb = pol_mb.update(items, kl_coef=0.1, ppo_epochs=1, mini_batches=2)
    assert out_ep["pg_loss"] == pytest.approx(-1.0, abs=1e-5)
    assert out_mb["pg_loss"] == pytest.approx(-1.0, abs=1e-5)
    assert out_ep["kl"] > 0.0
    assert out_mb["kl"] == pytest.approx(out_ep["kl"], rel=1e-4, abs=1e-6)


def test_startup_failure_closes_vllm_engine_and_bounded_shutdown(tiny_model, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from conlang_rl import rollout, train

    calls = []

    class FakeTimeoutClient:
        def shutdown(self, timeout=None):
            calls.append(("timeout", timeout))

    class FakeNoTimeoutClient:
        def shutdown(self):
            calls.append(("legacy", None))

    eng1 = object.__new__(rollout.VLLMEngine)
    eng1.llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=FakeTimeoutClient()))
    eng1.close()
    assert calls[0] == ("timeout", 5.0)

    eng2 = object.__new__(rollout.VLLMEngine)
    eng2.llm = SimpleNamespace(llm_engine=SimpleNamespace(engine_core=FakeNoTimeoutClient()))
    eng2.close()
    assert calls[1] == ("legacy", None)

    closed = {"n": 0}

    class FakeVLLM:
        frees_trainer_memory = False

        def __init__(self, *a, **kw):
            pass

        def sleep(self):
            pass

        def close(self):
            closed["n"] += 1

    monkeypatch.setattr(rollout, "VLLMEngine", FakeVLLM)
    monkeypatch.setattr("conlang_rl.policy.Policy.__init__", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom init")))
    out = tmp_path / "startup_fail"
    with pytest.raises(RuntimeError, match="boom init"):
        train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "vllm",
                    "--vllm-memory", "0.5", "--kv-cache-dtype", "auto", "--device", "cpu", "--steps", "1"])
    assert closed["n"] == 1
    assert not (out / ".train.lock").exists()


def test_stop_during_sample_and_save_every_zero(tiny_model, tmp_path, monkeypatch):
    import signal
    from conlang_rl import train
    from conlang_rl.puzzles import PuzzleStream

    orig_sample = PuzzleStream.sample
    calls = {"n": 0}

    def stop_on_step2_sample(self, n):
        calls["n"] += 1
        if calls["n"] == 2:
            sig_fn = signal.getsignal(signal.SIGINT)
            sig_fn(signal.SIGINT, None)
            sig_fn(signal.SIGINT, None)
        return orig_sample(self, n)

    monkeypatch.setattr(PuzzleStream, "sample", stop_on_step2_sample)
    out_stop = tmp_path / "stop_sample"
    train.main(["--model", str(tiny_model), "--out", str(out_stop), "--engine", "hf", "--device", "cpu",
                "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "10", "--no-sampler-guard", "--ot-layers", "2"])
    assert json.loads((out_stop / "checkpoints" / "step_1" / "state.json").read_text())["step"] == 1
    assert not (out_stop / ".train.lock").exists()

    monkeypatch.undo()
    with pytest.raises(SystemExit, match="--save-every"):
        train.main(["--out", str(tmp_path / "bad_save_every"), "--save-every", "-1"])

    out_zero = tmp_path / "save_every_zero"
    train.main(["--model", str(tiny_model), "--out", str(out_zero), "--engine", "hf", "--device", "cpu",
                "--steps", "2", "--puzzles-per-step", "2", "--group-size", "2", "--max-new-tokens", "6",
                "--answer-tokens", "0", "--save-every", "0", "--no-sampler-guard", "--ot-layers", "2"])
    assert not (out_zero / "checkpoints" / "step_1").exists()
    assert (out_zero / "checkpoints" / "step_2" / "state.json").exists()


def test_sketch_empty_completion_returns_zero_vector(tiny_model):
    from conlang_rl.grad_ot import scores
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2)
    before = [p.requires_grad for p in pol.params]
    prompt = torch.tensor(pol.chat_ids("hello"))
    u = pol.sketch(prompt, len(prompt), dim=64, seed=3)
    assert u.shape == (64,) and u.dtype == torch.float32 and torch.equal(u, torch.zeros(64))
    assert [p.requires_grad for p in pol.params] == before
    assert all(not w.requires_grad for w in pol.sketch_weights)

    non_empty = pol.sketch(torch.tensor(pol.chat_ids("hello") + [11, 22]), len(prompt), dim=64, seed=3)
    sk = torch.stack([non_empty, u])
    s, stats = scores(sk, [True, False], [2, 0])
    assert len(s) == 2 and "ot_w1" in stats


def test_non_finite_grad_skips_scheduler_and_writes_valid_json(tiny_model, monkeypatch):
    from conlang_rl.policy import Policy

    pol = Policy(str(tiny_model), "cpu", torch.float32, lr=1e-4, warmup_steps=3, sketch_layers=2)
    ids = torch.tensor(pol.chat_ids("p1") + [11, 22, 33, 44])
    items = [(ids, len(ids) - 4, 1.0, None)]
    epoch_before = pol.sched.last_epoch
    lr_before = pol.sched.get_last_lr()[0]

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **kw: torch.tensor(float("inf")))
    out = pol.update(items)
    assert out["stepped"] is False
    assert out["grad_norm"] is None
    assert out["non_finite_grad"] is True
    assert pol.sched.last_epoch == epoch_before
    assert pol.sched.get_last_lr()[0] == pytest.approx(lr_before)
    json.dumps(out, allow_nan=False)


def test_latest_checkpoint_skips_incomplete_and_non_numeric(tiny_model, tmp_path):
    from conlang_rl import train
    from conlang_rl.policy import Policy
    from conlang_rl.puzzles import PuzzleStream

    assert train.latest_checkpoint(tmp_path / "missing") is None

    out = tmp_path / "ckpts"
    (out / "checkpoints").mkdir(parents=True)
    pol = Policy(str(tiny_model), "cpu", torch.float32, sketch_layers=2)
    stream = PuzzleStream()
    train.save_checkpoint(out, 2, pol, stream, keep_checkpoints=0)

    (out / "checkpoints" / "step_5").mkdir()
    (out / "checkpoints" / "step_6").mkdir()
    (out / "checkpoints" / "step_6" / "state.json").write_text("{}")
    (out / "checkpoints" / "step_backup").mkdir()

    got = train.latest_checkpoint(out)
    assert got is not None and got.name == "step_2"


def test_is_degenerate_step_thresholds():
    from conlang_rl.train import is_degenerate_step

    assert not is_degenerate_step(0.0, 0.90, 0.05)  # unlucky batch on hard puzzles, still answering cleanly
    assert not is_degenerate_step(0.06, 0.15, 0.80)  # solved at least one -> not degenerate
    assert is_degenerate_step(0.0, 0.10, 0.85)  # Run 2 step 232-240 failure mode
    assert is_degenerate_step(0.0, 0.15, 0.0)  # collapsed non-answering gibberish


def _stub_batch(prompt_ids, n, good: bool):
    from conlang_rl.rollout import Sample

    if good:
        # Mix right + wrong per group so informative > 0 and adapter steps
        return [
            [
                Sample(list(ids), [11, 12], f"<think>ok</think><answer>{'good' if k == 0 else 'bad'}</answer>", "stop")
                for k in range(n)
            ]
            for ids in prompt_ids
        ]
    return [
        [Sample(list(ids), [99, 99], "junk token loop", "repetition") for _ in range(n)]
        for ids in prompt_ids
    ]


def test_sampler_guard_single_bad_batch_recovers(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade
    from conlang_rl.rollout import HFEngine

    calls = {"n": 0}

    def fake_gen(self, prompt_ids, n, *a, **kw):
        calls["n"] += 1
        return _stub_batch(prompt_ids, n, good=(calls["n"] != 1))

    monkeypatch.setattr(HFEngine, "generate", fake_gen)
    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade("<answer>good</answer>" in text, "<answer>" in text, "<answer>" in text, "good" if "<answer>good</answer>" in text else ("bad" if "<answer>" in text else None)))

    out = tmp_path / "guard_one_bad"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "2", "--puzzles-per-step", "2", "--group-size", "2", "--save-every", "1", "--ot-layers", "2"])
    assert calls["n"] == 3  # 1 skipped bad batch + 2 healthy steps
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl", encoding="utf-8")]
    assert [m["step"] for m in metrics] == [1, 2]
    assert (out / "checkpoints" / "step_2" / "state.json").exists()


def test_sampler_guard_trips_after_two_bad_batches_keeps_last_checkpoint(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade
    from conlang_rl.rollout import HFEngine

    calls = {"n": 0}

    def fake_gen(self, prompt_ids, n, *a, **kw):
        calls["n"] += 1
        return _stub_batch(prompt_ids, n, good=(calls["n"] == 1))

    monkeypatch.setattr(HFEngine, "generate", fake_gen)
    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade("<answer>good</answer>" in text, "<answer>" in text, "<answer>" in text, "good" if "<answer>good</answer>" in text else ("bad" if "<answer>" in text else None)))

    out = tmp_path / "guard_two_bad"
    with pytest.raises(SystemExit, match="sampler output looks corrupted.*resume"):
        train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                    "--steps", "5", "--puzzles-per-step", "2", "--group-size", "2", "--save-every", "1", "--ot-layers", "2"])
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl", encoding="utf-8")]
    assert [m["step"] for m in metrics] == [1]
    assert (out / "checkpoints" / "step_1" / "state.json").exists()
    assert not (out / "checkpoints" / "step_2").exists()
    assert not (out / ".train.lock").exists()


def test_sampler_guard_restarts_vllm_once_then_recovers_or_stops(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import rollout, train
    from conlang_rl.grading import Grade

    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade("<answer>good</answer>" in text, "<answer>" in text, "<answer>" in text, "good" if "<answer>good</answer>" in text else ("bad" if "<answer>" in text else None)))

    def make_stub_vllm(plan_by_engine):
        created = []
        closed = []
        adapters = []

        class StubVLLM:
            frees_trainer_memory = False

            def __init__(self, *a, **kw):
                self.idx = len(created)
                self.step_calls = 0
                created.append(self.idx)

            def sleep(self):
                pass

            def set_adapter(self, path, version):
                adapters.append((self.idx, str(path), version))

            def generate(self, prompt_ids, n, *a, **kw):
                seq = plan_by_engine[self.idx]
                good = seq[min(self.step_calls, len(seq) - 1)]
                self.step_calls += 1
                return _stub_batch(prompt_ids, n, good=good)

            def close(self):
                closed.append(self.idx)

        return StubVLLM, created, closed, adapters

    # (a) Healthy step 1 -> 2 bad batches -> restarts engine cleanly with step-1 adapter -> healthy step 2
    StubA, created_a, closed_a, adapters_a = make_stub_vllm([[True, False, False], [True]])
    monkeypatch.setattr(rollout, "VLLMEngine", StubA)
    out_a = tmp_path / "vllm_recover"
    train.main(["--model", str(tiny_model), "--out", str(out_a), "--engine", "vllm", "--vllm-memory", "0.5",
                "--kv-cache-dtype", "auto", "--device", "cpu", "--steps", "2", "--puzzles-per-step", "2",
                "--group-size", "2", "--save-every", "1", "--ot-layers", "2"])
    assert created_a == [0, 1] and closed_a == [0, 1]
    assert any(eng_idx == 1 and ver == 1 and "step_1" in path for eng_idx, path, ver in adapters_a)
    assert [json.loads(l)["step"] for l in open(out_a / "metrics.jsonl", encoding="utf-8")] == [1, 2]

    # (b) Healthy step 1 -> 2 bad batches -> restarts once -> 2 more bad batches -> stops cleanly preserving step_1
    StubB, created_b, closed_b, _ = make_stub_vllm([[True, False, False], [False, False]])
    monkeypatch.setattr(rollout, "VLLMEngine", StubB)
    out_b = tmp_path / "vllm_fail_after_restart"
    with pytest.raises(SystemExit, match="sampler output looks corrupted.*after engine restart"):
        train.main(["--model", str(tiny_model), "--out", str(out_b), "--engine", "vllm", "--vllm-memory", "0.5",
                    "--kv-cache-dtype", "auto", "--device", "cpu", "--steps", "5", "--puzzles-per-step", "2",
                    "--group-size", "2", "--save-every", "1", "--ot-layers", "2"])
    assert created_b == [0, 1] and closed_b == [0, 1]
    assert (out_b / "checkpoints" / "step_1" / "state.json").exists()
    assert not (out_b / "checkpoints" / "step_2").exists()
    assert not (out_b / ".train.lock").exists()


def test_no_sampler_guard_disables_guard(tiny_model, tmp_path, monkeypatch):
    from conlang_rl import train
    from conlang_rl.grading import Grade
    from conlang_rl.rollout import HFEngine

    assert train.parse_args(["--out", "x"]).no_sampler_guard is False
    monkeypatch.setattr(HFEngine, "generate", lambda self, prompt_ids, n, *a, **kw: _stub_batch(prompt_ids, n, good=False))
    monkeypatch.setattr(train, "grade_sample", lambda text, ans: Grade(False, False, False, None))

    out = tmp_path / "guard_off"
    train.main(["--model", str(tiny_model), "--out", str(out), "--engine", "hf", "--device", "cpu",
                "--steps", "2", "--puzzles-per-step", "2", "--group-size", "2", "--save-every", "1",
                "--no-sampler-guard", "--ot-layers", "2"])
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl", encoding="utf-8")]
    assert [m["step"] for m in metrics] == [1, 2]
    assert (out / "checkpoints" / "step_2" / "state.json").exists()
