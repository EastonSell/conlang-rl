"""The head that writes LoRAs: it starts empty, learns, resumes, and its LoRAs load in peft."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from conlang_rl import train_head as run
from conlang_rl.head import AdaptedModel, load_head, save_lora


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny")
    tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    config = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, tie_word_embeddings=True, max_position_embeddings=8192)
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def arguments(tiny, out, *more):
    return ["--model", tiny, "--out", str(out), "--device", "cpu", "--workers", "0", "--width", "64", "--depth", "2", "--languages-per-step", "2", "--tasks", "8",
            "--score-languages", "4", "--warmup-steps", "5", "--lr", "1e-3", "--read-first", "0", *more]


def lessons(split="train", twins=0.5, **change):
    args = run.parse_args(["--out", "x", "--tasks", "8"])
    return run.Lessons(run.TRAIN_SEED, {**run.lesson_options(args), **change}, ["latin"], twins, split)


def random_lora(model):
    """What a trained head might write: nothing empty."""
    head = model.new_head(width=64, depth=1)
    for layer in head.write_b.values():
        torch.nn.init.normal_(layer.weight, std=0.02)
    with torch.no_grad():
        return model.write(head, "a document")


def test_it_starts_as_the_model_it_was_given(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    ids = torch.tensor([model.tok("the king sleeps")["input_ids"]])
    plain = model.model(ids).logits
    with torch.no_grad():
        model.adapter = model.write(model.new_head(width=64, depth=2), "Grammar: word order is free.")
        assert torch.equal(model.model(ids).logits, plain)


def test_an_exported_lora_does_the_same_as_the_one_worn(tiny, tmp_path):
    peft = pytest.importorskip("peft")
    model = AdaptedModel(tiny, "cpu", torch.float32)
    ids = torch.tensor([model.tok("the king sleeps in the castle")["input_ids"]])
    plain = model.model(ids).logits
    model.adapter = random_lora(model)
    worn = model.model(ids).logits
    save_lora(model.adapter, tmp_path / "lora", tiny)
    loaded = peft.PeftModel.from_pretrained(transformers.AutoModelForCausalLM.from_pretrained(tiny), tmp_path / "lora").eval()
    with torch.no_grad():
        assert torch.allclose(loaded(ids).logits, worn, atol=1e-5)
    assert not torch.allclose(plain, worn, atol=1e-3)


def test_reading_a_document_ignores_the_lora_being_worn(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    before = model.read("Grammar", [1, 3])
    model.adapter = random_lora(model)
    after = model.read("Grammar", [1, 3])
    assert all(torch.equal(a, b) for a, b in zip(before, after)) and model.adapter is not None


def test_reading_stops_early_with_the_same_states(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    ids = torch.tensor([model.tok("Grammar of Ana", add_special_tokens=False)["input_ids"]])
    whole = model.model.model(ids, output_hidden_states=True).hidden_states
    ran = []

    def note(*_):
        ran.append(3)

    hook = model.model.model.layers[2].register_forward_hook(note)
    states = model.read("Grammar of Ana", [2, 1])
    hook.remove()
    assert not ran and torch.equal(states[0], whole[2][0]) and torch.equal(states[1], whole[1][0])


def test_two_passes_give_the_same_gradient_as_one(tiny):
    """learn_from splits the backward pass in two to save memory; the head must not be able to tell."""
    model = AdaptedModel(tiny, "cpu", torch.float32)
    torch.manual_seed(1)
    head = model.new_head(width=64, depth=1, rules=run.RULES)
    for layer in head.write_b.values():
        torch.nn.init.normal_(layer.weight, std=0.02)
    lesson = next(found[0] for found in (lessons(twins=1.0)[i] for i in range(50)) if found)
    tasks = run.encode(model, lesson)
    usual, spread = head.usual.clone(), head.spread.clone()
    run.learn_from(model, head, lesson, tasks, 1.0, 300, rules=0.5, fork=2.0)
    assert not torch.equal(usual, head.usual)  # it takes note of every document
    head.usual.copy_(usual)
    head.spread.copy_(spread)
    split = {name: p.grad.clone() for name, p in head.named_parameters()}
    head.zero_grad()
    slots, rule_slots = model.think(head, lesson["document"])
    model.adapter = model.lora(head, slots)
    errors, odds = run.task_losses(model, tasks)
    assert len(odds)
    (errors.mean() + 2.0 * torch.nn.functional.softplus(-odds).sum() / len(tasks) + 0.5 * head.rule_error(rule_slots, run.stated(lesson))[0]).backward()
    model.adapter = None
    for name, p in head.named_parameters():
        assert torch.allclose(split[name], p.grad, atol=1e-5, rtol=1e-3), name


def test_passes_keep_every_task_and_stay_within_the_budget():
    tasks = [([0] * n, 1, "text", None) for n in (5, 90, 40, 300, 12, 41, 77)]
    parts = list(run.passes(tasks, 200))
    assert sorted(len(t[0]) for part in parts for t in part) == sorted(len(t[0]) for t in tasks)
    assert all(len(part) == 1 or len(part) * max(len(t[0]) for t in part) <= 200 for part in parts)


def test_draws_repeat_stay_in_their_split_and_keep_twins_together():
    draws = lessons(twins=1.0)
    found = [draws[i] for i in range(25)]
    assert found == [draws[i] for i in range(25)]
    pairs = [pair for pair in found if pair]
    assert pairs and all(len(pair) == 2 and pair[0]["twin_rule"] != pair[1]["twin_rule"] for pair in pairs)
    assert all(lesson["split"] == "train" and lesson["script"] == "latin" for pair in pairs for lesson in pair)
    assert all(lesson["split"] == "test" for i in range(60) for lesson in lessons("test", twins=0.0)[i])


def test_only_the_answer_is_trained_on(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    lesson = next(found[0] for found in (lessons()[i] for i in range(50)) if found)
    for (ids, start, kind, _), task in zip(run.encode(model, lesson), lesson["tasks"]):
        answer = model.tok.decode(ids[start:])
        assert answer.endswith("<|im_end|>")
        if kind == "text":  # the tokenizer may compose accents, which the grader treats as the same
            assert run.gen.normalize(answer[:-len("<|im_end|>")]) == run.gen.normalize(task["text"])
        assert lesson["document"] not in model.tok.decode(ids)
        if kind not in ("text", "english"):
            assert run.gen.check({"answers": task["answers"], "direction": kind, "spaces": lesson["spaces"]}, answer)


def test_a_fork_is_where_twins_part(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    one, two = next(found for found in (lessons(twins=1.0)[i] for i in range(50)) if found)
    encoded = run.encode(model, one)
    rivals = [task.get("rival") for task in one["tasks"]]
    assert sum(r is not None for r in rivals) >= 3
    _, odds = run.task_losses(model, encoded)
    odds = iter(odds.tolist())
    for (ids, start, _, fork), rival in zip(encoded, rivals):
        assert (fork is None) == (rival is None)
        if fork:
            place, mine, its = fork
            other = model.tok(f"<answer>{rival}</answer><|im_end|>", add_special_tokens=False)["input_ids"]
            assert ids[place] == mine != its == other[place - start] and ids[start:place] == other[:place - start]
            logits = model.model(torch.tensor([ids])).logits[0, place - 1]
            assert next(odds) == pytest.approx(float(logits[mine] - logits[its]), abs=1e-3)


def test_unknown_scripts_are_refused():
    with pytest.raises(SystemExit):
        run.script_choices("latin,klingon")


def test_a_run_learns_resumes_and_writes_loras(tiny, tmp_path, capsys):
    out = tmp_path / "run"
    first = arguments(tiny, out, "--fixed-languages", "3", "--twins", "0", "--steps", "30", "--save-every", "30", "--score-every", "30")
    run.main(first)
    log = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    losses = [m["loss"] for m in log if "loss" in m]
    assert len(losses) == 30 and sum(losses[-3:]) < sum(losses[:3]) - 0.6  # a random model cannot go far
    scores = [m["score"] for m in log if "score" in m]
    assert len(scores) == 2
    assert {"right/language", "none/language", "wrong/language", "own rule/language", "twin's rule/language"} <= set(scores[0]["loss"])
    assert scores[0]["loss"]["right/language"] == pytest.approx(scores[0]["loss"]["none/language"])  # empty LoRA
    draws = json.loads((out / "checkpoints" / "step_30" / "state.json").read_text())["draws"]

    run.main(arguments(tiny, out, "--fixed-languages", "3", "--twins", "0", "--steps", "32", "--save-every", "30", "--score-every", "100"))
    log = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in log if "loss" in m] == list(range(1, 33))
    assert json.loads((out / "checkpoints" / "step_32" / "state.json").read_text())["draws"] > draws

    from conlang_rl import adapt

    document = tmp_path / "language.txt"
    document.write_text("Grammar of Ana:\n- Word order: subject, verb.\n\nGlossary: king = ta", encoding="utf-8")
    adapt.main(["--head", str(out), "--document", str(document), "--out", str(tmp_path / "lora"), "--device", "cpu"])
    assert (tmp_path / "lora" / "adapter_model.safetensors").exists()
    head, settings = load_head(out / "checkpoints" / "step_32", "cpu")
    assert settings["step"] == 32 and settings["model"] == tiny


def test_half_the_ranks_are_shared_and_the_rest_depend_on_the_document(tiny):
    model = AdaptedModel(tiny, "cpu", torch.float32)
    head = model.new_head(width=64, depth=1, rules=run.RULES)
    for layer in head.write_b.values():
        torch.nn.init.normal_(layer.weight, std=0.02)
    documents = [lesson["document"] for i in range(6) for lesson in lessons()[i]][:4]
    with torch.no_grad():
        head.remember(torch.stack([model.think(head, d)[0] for d in documents]))
        one, two = (model.write(head, d)[(0, "q_proj")][1] for d in documents[:2])
    assert torch.equal(one[:4], two[:4])
    assert all((one[i:i + 2] - two[i:i + 2]).norm() > 0.5 * one[i:i + 2].norm() for i in (4, 6))  # from the rules, and from the whole document


def test_it_learns_to_read_first(tiny, tmp_path, capsys):
    out = tmp_path / "reads"
    run.main(arguments(tiny, out, "--read-first", "200", "--steps", "1", "--score-every", "100"))
    log = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    reading = [m for m in log if "reading" in m]
    assert reading[-1]["reading"] == 200 and 0 < reading[-1]["rules_right_new"] < 1
    assert "rules" in next(m for m in log if "score" in m)["score"] and "rules" in next(m for m in log if "by_task" in m)["by_task"]
    assert (out / "reader.pt").exists()


def test_every_rule_a_document_states_has_a_value_the_head_knows():
    for i in range(40):
        for lesson in lessons()[i]:
            assert all(value in run.RULES[name] for name, value in run.stated(lesson).items())


def test_the_baseline_puts_the_document_in_the_prompt(tiny, tmp_path, monkeypatch):
    seen = []

    def reply(self, prompts, **options):
        seen.extend(prompts)
        return ["<answer>no</answer>"] * len(prompts)
    monkeypatch.setattr(AdaptedModel, "generate", reply)
    run.main(arguments(tiny, tmp_path / "b", "--baseline"))
    assert seen and all("Grammar of" in p and "Glossary" in p and "step by step" in p for p in seen)
    assert json.loads((tmp_path / "b" / "baseline.json").read_text())["correct"]["all"] == 0
