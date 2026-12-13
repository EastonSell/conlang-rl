"""Two RL steps end to end on the CPU with a tiny random Qwen3 and transformers sampling (no GPU, no vLLM)."""
import json
import random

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
                    "--save-every", "2", "--ot-layers", "2"])
        return [json.loads(l) for l in open(out / "metrics.jsonl")]

    metrics = run(2)
    assert [m["step"] for m in metrics] == [1, 2]
    assert all(m["stepped"] for m in metrics)
    if method == "grad-ot":
        assert all("ot_w1" in m for m in metrics)
    assert (out / "checkpoints" / "step_2" / "adapter" / "adapter_model.safetensors").exists()
    assert [m["step"] for m in run(3)] == [1, 2, 3]  # resumes from the step-2 checkpoint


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
