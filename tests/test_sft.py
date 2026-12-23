"""Fine-tuning on worked solutions, and scoring on fresh puzzles of the benchmark's kind."""
import json
from collections import Counter

import pytest

from conlang_rl import conlang_gen as gen
from conlang_rl.puzzles import BUCKETS, PER_CELL, fresh_puzzles

FIRST = 7_500_000


def test_fresh_puzzles_have_the_benchmarks_balance_and_kind_of_language():
    puzzles = fresh_puzzles(48, first_seed=FIRST)
    counts = Counter((p["mode"], p["script"], p["direction"]) for p in puzzles)
    assert counts == {b: PER_CELL[b[1]] * 48 // 240 for b in BUCKETS}
    assert len({p["puzzle_id"] for p in puzzles}) == 48
    for p in puzzles:
        built = gen.build_puzzle(p["seed"], p["mode"], p["direction"], p["script"])
        assert built["split"] == "test" and built["prompt"] == p["prompt"] and built["answers"] == p["answers"]


def test_fresh_puzzles_are_the_same_every_time():
    assert fresh_puzzles(16, first_seed=FIRST) == fresh_puzzles(16, first_seed=FIRST)


def test_fresh_puzzles_need_a_balanced_count():
    with pytest.raises(ValueError):
        fresh_puzzles(50)


def test_writer_can_lean_towards_olympiad(tmp_path):
    from conlang_rl import worked

    out = tmp_path / "w.jsonl"
    worked.main(["--count", "40", "--olympiad", "0.7", "--start", str(FIRST), "--workers", "2", "--out", str(out)])
    modes = Counter(json.loads(line)["mode"] for line in out.read_text(encoding="utf-8").splitlines())
    assert modes == {"olympiad": 28, "grammar": 12}


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = tmp_path_factory.mktemp("tiny")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    config = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def rows(n):
    return [{"prompt": f"puzzle {i}", "completion": f"<think>\nstep {i}\n</think>\n\n<answer>ka</answer>"} for i in range(n)]


def test_an_example_is_the_chat_prompt_then_the_solution_then_the_end_token(tiny_model):
    import torch

    from conlang_rl.policy import Policy
    from conlang_rl.sft import encode

    pol = Policy(str(tiny_model), "cpu", torch.float32)
    ids, n_prompt = encode(pol, rows(1)[0])
    assert ids[:n_prompt] == pol.chat_ids("puzzle 0")
    assert pol.tok.decode(ids[n_prompt:]) == rows(1)[0]["completion"] + "<|im_end|>"


def test_training_lowers_held_out_loss_and_writes_a_loadable_adapter(tiny_model, tmp_path):
    from conlang_rl import sft

    data, out = tmp_path / "d.jsonl", tmp_path / "run"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows(24)), encoding="utf-8")
    sft.main(["--model", str(tiny_model), "--data", str(data), "--out", str(out), "--device", "cpu", "--batch-size", "4",
              "--lr", "1e-2", "--warmup-steps", "1", "--holdout", "4"])
    log = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in log if "loss" in m] == [1, 2, 3, 4, 5]
    held = [m["held_out_loss"] for m in log if "held_out_loss" in m]
    assert held[-1] < held[0]
    assert (out / "checkpoints" / "step_5" / "adapter" / "adapter_model.safetensors").exists()
    assert json.loads((out / "config.json").read_text())["model"] == str(tiny_model)
    with pytest.raises(SystemExit):
        sft.main(["--model", str(tiny_model), "--data", str(data), "--out", str(out), "--device", "cpu"])
