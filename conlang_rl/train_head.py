"""Train a head that reads a document about an invented language and writes a LoRA that makes the model speak it.

    python -m conlang_rl.train_head --out runs/head-1

Every step draws new languages from version two of the generator. For each one, the head reads its document and writes a LoRA; the frozen
starting model (R6) wears it and does the language's tasks without seeing the document; and the error on the right answers trains the head.
Stop with Ctrl+C whenever you like: the same command carries on from the last checkpoint.

Every --score-every steps it scores languages it has never trained on, in four ways:
    right     the LoRA written from the language's own document
    none      no LoRA: what the starting model gets by guessing
    wrong     the LoRA written from another language's document
    twin      on sentences where one rule matters, the LoRA of the language that has that rule against the LoRA of its twin that does not
If right is no better than wrong, the head is ignoring the document. If own is no better than twin, it has learned words but not rules.

Once, before or after: what the starting model gets with the document in its prompt, which is the score to beat.
    python -m conlang_rl.train_head --out runs/head-1 --baseline
"""
from __future__ import annotations

import argparse
import json
import random
import signal
import time
from collections import defaultdict
from pathlib import Path

from . import conlang_gen2 as gen

START_MODEL = "EastonS/qwen3-1.7b-conlang-r6"
# Scripts that cost few tokens: each letter is a token or less for Qwen's tokenizer
CHEAP = ("latin", "latin", "latin", "cyrillic", "greek", "hebrew", "arabic", "hangul", "chinese", "kanji and kana", "manyogana")
TRAIN_SEED, SCORE_SEED, READ_SEED = 5 * 10**9, 4 * 10**9, 6 * 10**9  # away from each other and from version one's seeds
# The grammar settings a document always states, and the values each can have. The head has to name them.
RULES = {name: sorted(set(gen.KNOBS[name]), key=str) for name in (
    "order", "adjective", "numeral", "demonstrative", "possessor", "oblique", "case", "plural", "definite", "past", "future", "negation", "possession", "own", "question",
    "copula", "subject_index", "object_index", "ongoing", "classifiers", "evidential", "dual", "few", "concord", "class_prefix", "gender",
    "command", "subordinator", "subordinate_first")}


CONTRAST = 0.5  # the share of a twin's tasks that the one different rule changes
READ_FIRST, READ_RATE, READ_BATCH = 4000, 3e-4, 8  # a head that saw 472 languages four times with these settings could read new ones


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=START_MODEL, help="the frozen starting model: repo, repo@version or folder")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many (0: run until stopped)")
    data = ap.add_argument_group("languages")
    data.add_argument("--scripts", default="latin", help="latin; cheap (a mix that costs few tokens); all (every script); or names separated by commas")
    data.add_argument("--size", type=int, default=1, help="words per language: 1 is about 30, 4 is about 60")
    data.add_argument("--tasks", type=int, default=24, help="tasks per language")
    data.add_argument("--english", type=float, default=0.2, help="share of tasks in plain English")
    data.add_argument("--twins", type=float, default=0.8, help="chance that a draw is a pair of languages that differ in one rule")
    data.add_argument("--world", choices=("mixed", "real", "wild"), default="mixed")
    data.add_argument("--fixed-languages", type=int, default=0, help="train on this many languages over and over (0: always new ones); to check that it can learn at all")
    data.add_argument("--max-document", type=int, default=4096, help="skip languages whose document has more tokens")
    data.add_argument("--workers", type=int, default=6, help="processes that make languages")
    fit = ap.add_argument_group("training")
    fit.add_argument("--languages-per-step", type=int, default=8)
    fit.add_argument("--tokens-per-pass", type=int, default=1536, help="about 2.7 GB of GPU memory per 1,000 with R6, on top of roughly 5; lower it if memory runs out")
    fit.add_argument("--lr", type=float, default=3e-4, help="for the network; the LoRA's shared ranks learn ten times faster")
    fit.add_argument("--warmup-steps", type=int, default=100)
    fit.add_argument("--read-first", type=int, default=READ_FIRST, help="before anything else, this many languages where the head only names the grammar's rules; the model does no tasks, so it is quick")
    fit.add_argument("--fork", type=float, default=1.0, help="weight of choosing the language's next word over its twin's, at the one place where their answers part")
    fit.add_argument("--rules", type=float, default=0.1, help="weight of naming the rules after that (0: off)")
    shape = ap.add_argument_group("the head")
    shape.add_argument("--rank", type=int, default=8)
    shape.add_argument("--width", type=int, default=512)
    shape.add_argument("--depth", type=int, default=4)
    score = ap.add_argument_group("scoring and saving")
    score.add_argument("--score-every", type=int, default=250)
    score.add_argument("--score-languages", type=int, default=16, help="held-out languages to score on, half of them in twin pairs")
    score.add_argument("--save-every", type=int, default=250)
    score.add_argument("--keep", type=int, default=3, help="checkpoints to keep")
    score.add_argument("--baseline", action="store_true", help="only score the starting model with the document in its prompt, then stop")
    ap.add_argument("--gpu", default="largest")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.score_languages < 4:
        ap.error("--score-languages needs at least 4, to have twins and strangers to compare with")
    return args


# languages

def script_choices(text: str) -> list[str | None]:
    if text == "all":
        return [None]  # the generator's own mix
    names = list(CHEAP) if text == "cheap" else [s.strip() for s in text.split(",")]
    unknown = set(names) - set(gen.world()["scripts"])
    if unknown:
        raise SystemExit(f"Unknown scripts: {', '.join(sorted(unknown))}. See python -m conlang_rl.conlang_gen2 list")
    return names


def lesson_options(args) -> dict:
    return {"tasks": args.tasks, "size": args.size, "mix": gen.lesson_mix(args.english), "world_kind": args.world}


class Lessons:
    """Draw number i: one language, a twin pair, or nothing. Plain indexing, so a run can pick up exactly where it stopped."""

    def __init__(self, first_seed: int, options: dict, scripts: list, twins: float, split: str, fixed: int = 0):
        self.first_seed, self.options, self.scripts, self.twins, self.split, self.fixed = first_seed, options, scripts, twins, split, fixed

    def __len__(self) -> int:
        return 10**9

    def __getitem__(self, i: int) -> list[dict]:
        """Twins also get `rival` on the sentences that their one rule changes: what the other twin would say."""
        seed = self.first_seed + (i % self.fixed if self.fixed else i)
        rng = random.Random(seed)
        script = rng.choice(self.scripts)
        if script == "latin":
            options = {**self.options, "mix": {k: v for k, v in self.options["mix"].items() if k != "to_ipa"}}  # its spelling is nearly IPA already
        else:
            options = self.options
        if rng.random() < self.twins:
            found = gen.build_twin_lessons(seed, script=script, **{"contrast": CONTRAST, **options}) or []
        else:
            found = [gen.build_lesson(seed, script=script, **options)]
        if None in found or any(lesson["split"] != self.split for lesson in found):
            return []
        if len(found) == 2:
            for lesson, other in (found, found[::-1]):
                said = {(t["task"], t["english"]): t for t in other["tasks"] if t["task"].startswith("to_language")}
                for task in lesson["tasks"]:
                    rival = said.get((task["task"], task.get("english")))
                    if rival and not set(rival["answers"]) & set(task["answers"]):
                        task["rival"] = rival["text"]
        return found


def keep_as_is(batch):
    return batch[0]


def draws_of(lessons: Lessons, start: int, workers: int):
    """Draws from number `start` on, made ahead of time by other processes."""
    from torch.utils.data import DataLoader

    return iter(DataLoader(lessons, batch_size=1, sampler=range(start, len(lessons)), num_workers=workers, collate_fn=keep_as_is, prefetch_factor=4 if workers else None))


def completion(task: dict) -> tuple[str, str]:
    """A task as (what the model is asked, what it should write)."""
    if task["task"] == "text":
        return task["prompt"], task["text"]
    kind = task["task"].removesuffix("_words_given")
    answer = {"to_language": task.get("text"), "to_english": task.get("english"), "to_ipa": task.get("ipa")}.get(kind) or task["answers"][0]
    return task["prompt"], f"<answer>{answer}</answer>"


def encode(model, lesson: dict) -> list[tuple[list[int], int, str, tuple | None]]:
    """Each task's tokens, how many of them are the question, its kind, and its fork: where the twin's answer parts from this one, the token
    that comes next here, and the one that comes next in the twin."""
    out = []
    for task in lesson["tasks"]:
        if task["task"] == "text":
            task["prompt"] = f"Write four sentences in {lesson['language']}."
        question, answer = completion(task)
        start = model.tok(model.chat(question), add_special_tokens=False)["input_ids"]
        tokens, fork = start + model.tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"], None
        if "rival" in task:
            other = start + model.tok(completion({**task, "text": task["rival"]})[1] + "<|im_end|>", add_special_tokens=False)["input_ids"]
            fork = next(((place, mine, its) for place, (mine, its) in enumerate(zip(tokens, other)) if mine != its), None)
        out.append((tokens, len(start), task["task"], fork))
    return out


# the error

def task_losses(model, tasks: list[tuple[list[int], int, str, tuple | None]]):
    """Under the LoRA the model is wearing: the mean error per answer token of each task; and for the tasks with a fork, in order, how much it
    favours this language's next token over the twin's there (log odds)."""
    import torch

    longest = max(task_length(task) for task in tasks)
    ids = torch.full((len(tasks), longest), model.pad, device=model.device)
    mask = torch.zeros_like(ids)
    wanted = torch.zeros_like(ids, dtype=torch.bool)
    for row, (tokens, start, _, _) in enumerate(tasks):
        ids[row, :len(tokens)] = torch.tensor(tokens, device=model.device)
        mask[row, :len(tokens)] = 1
        wanted[row, start - 1:len(tokens) - 1] = True  # the token before each answer token predicts it
    hidden = model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    rows, places = wanted.nonzero(as_tuple=True)
    logits = model.model.lm_head(hidden[rows, places]).float()
    errors = torch.nn.functional.cross_entropy(logits, ids[rows, places + 1], reduction="none")
    totals = torch.zeros(len(tasks), device=model.device).index_add_(0, rows, errors)
    first = torch.cumsum(wanted.sum(1), 0) - wanted.sum(1)  # where each task's answer begins in `logits`
    forks = [(int(first[row]) + fork[0] - start, *fork[1:]) for row, (_, start, _, fork) in enumerate(tasks) if fork]
    at, mine, its = torch.tensor(forks, dtype=torch.long, device=model.device).view(-1, 3).unbind(1)
    return totals / wanted.sum(1), logits[at, mine] - logits[at, its]


def passes(tasks: list, budget: int):
    """Tasks in groups of similar length that stay within a number of tokens, counting the padding."""
    part = []
    for task in sorted(tasks, key=task_length):
        if part and (len(part) + 1) * task_length(task) > budget:
            yield part
            part = []
        part.append(task)
    if part:
        yield part


def stated(lesson: dict) -> dict:
    """The rules a lesson's document states."""
    rules = lesson["typology"]
    return {name: rules[name] for name in RULES if not (name == "order" and rules["free_order"])}


def learn_from(model, head, lesson: dict, tasks: list, share: float, budget: int, rules: float = 0.0, fork: float = 0.0) -> dict[str, list[float]]:
    """Add one language's gradients to the head. The model's pass and the head's are done one after the other, so that the GPU never
    holds both. `rules` is the weight of naming the grammar's rules.

    `fork` is the weight of choosing this language's next word over its twin's where their answers part. Spelling well pays far more in the
    ordinary error than word order does, and helps every language alike, so a head can do well for long while writing one LoRA for all. At a
    fork that gains nothing: what helps one twin hurts the other."""
    import torch

    slots, rule_slots = model.think(head, lesson["document"])
    written = model.lora(head, slots)
    worn = {place: (a.detach().requires_grad_(), b.detach().requires_grad_()) for place, (a, b) in written.items()}
    model.adapter = worn
    losses = defaultdict(list)
    for part in passes(tasks, budget):
        errors, odds = task_losses(model, part)
        ((errors.sum() + fork * torch.nn.functional.softplus(-odds).sum()) * share / len(tasks)).backward()
        if len(odds):
            losses["fork"] += torch.nn.functional.softplus(-odds).tolist()
        for (_, _, kind, _), error in zip(part, errors.tolist()):
            losses[kind].append(error)
    model.adapter = None
    outputs = [tensor for pair in written.values() for tensor in pair]
    gradients = [tensor.grad for pair in worn.values() for tensor in pair]
    if rules:
        error, _ = head.rule_error(rule_slots, stated(lesson))
        losses["rules"].append(error.item())
        outputs.append(error * rules * share)
        gradients.append(None)
    torch.autograd.backward(outputs, gradients)
    head.remember(slots)
    return losses


def find_usual(args, model, head, options: dict, scripts: list, documents: int = 48) -> None:
    """What the head makes of documents in general, before it writes its first LoRA."""
    import torch

    slots = []
    with torch.no_grad():
        for found in draws_of(Lessons(READ_SEED - 10**8, {**options, "tasks": 1}, scripts, 0.0, "train"), 0, 0):
            slots += [model.think(head, lesson["document"])[0].float() for lesson in found]
            if len(slots) >= documents:
                break
    head.remember(torch.stack(slots))


def rules_named(model, head, lessons: list[dict]) -> float:
    """How many of these languages' rules the head names right."""
    import torch

    right = []
    with torch.no_grad():
        for lesson in lessons:
            right += head.rule_error(model.think(head, lesson["document"], only_rules=True)[1], stated(lesson))[1].values()
    return sum(right) / len(right)


def learn_to_read(args, model, head, optimizer, options: dict, scripts: list, unseen: list[dict], record) -> None:
    """The head names the rules of new grammars, and the model does no tasks. A language costs one look at its document, so the head sees
    thousands in the time that hundreds of full steps would take, and starts on its LoRAs able to find the rules."""
    import torch

    lessons = Lessons(READ_SEED, {**options, "tasks": 1, "contrast": 1.0}, scripts, 1.0, "train")
    seen, step, began, errors, right = 0, 0, time.time(), [], []
    last = max(1, args.read_first // READ_BATCH)
    for found in draws_of(lessons, 0, args.workers):
        for lesson in found:
            if len(model.tok(lesson["document"])["input_ids"]) > args.max_document:
                continue
            error, named = head.rule_error(model.think(head, lesson["document"], only_rules=True)[1], stated(lesson))
            (error / READ_BATCH).backward()
            errors.append(error.item())
            right += named.values()
            seen += 1
            if seen % READ_BATCH:
                continue
            step += 1
            take_step(head, optimizer, READ_RATE * min(1.0, step / 50, 1.1 - step / last))
            if step % 50 == 0 or step == last:
                known = rules_named(model, head, unseen)
                record(reading=seen, rules_loss=mean(errors), rules_right=mean(right), rules_right_new=known, minutes=(time.time() - began) / 60)
                print(f"learning to read: {seen} languages | {mean(right):.1%} of rules named right, {known:.1%} in the scoring languages | {(time.time() - began) / 60:.1f} min", flush=True)
                errors, right = [], []
        if step >= last:
            if known < 0.9:
                print(f"The head cannot read well yet: {known:.0%} of rules, and guessing gets about half. LoRAs it writes now will mix up rules. "
                      f"Consider deleting {args.out / 'reader.pt'} and starting again with a larger --read-first.", flush=True)
            return


def take_step(head, optimizer, rate: float) -> float:
    """One optimizer step, unless the gradient is not a number. Returns the gradient's size."""
    import torch

    norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
    for group in optimizer.param_groups:
        group["lr"] = rate * group.get("share", 1.0)
    if norm == norm and norm != float("inf"):
        optimizer.step()
    else:
        print("skipped a step: the gradient was not a number", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return norm


def task_length(task) -> int:
    return len(task[0])


# scoring

TRANSLATION = ("to_language", "to_english", "to_ipa")
GROUPS = ("language", "words", "grammar", "english")


def group_of(kind: str) -> str:
    """What a task needs: the whole language, only its words, only its grammar, or only English."""
    return {"english": "english", "words": "words"}.get(kind) or ("grammar" if kind.endswith("_words_given") else "language")


def scoring_languages(args, options: dict, scripts: list) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """Held-out languages: single ones, and twin pairs. The same ones every time."""
    singles, pairs = [], []
    seed = SCORE_SEED
    while len(singles) < args.score_languages // 2:
        singles += Lessons(seed, options, scripts, 0.0, "test")[0]
        seed += 1
    while len(pairs) < max(1, args.score_languages // 4):
        pair = Lessons(seed, options, scripts, 1.0, "test")[0]
        seed += 1
        if len(pair) == 2 and differing(*pair):
            pairs.append(tuple(pair))
    return singles, pairs


def differing(first: dict, second: dict, kind: str = "to_language") -> list[dict]:
    """The first twin's tasks of a kind whose answer the one different rule changes."""
    other = {t["english"]: t["answers"] for t in second["tasks"] if t["task"] == kind}
    return [t for t in first["tasks"] if t["task"] == kind and t["english"] in other and not set(t["answers"]) & set(other[t["english"]])]


def mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def grade(model, lesson: dict, tasks: list[dict]) -> list[bool]:
    """Whether the model, wearing its current LoRA, answers each task exactly right."""
    replies = model.generate([t["prompt"] for t in tasks], max_new_tokens=200)
    return [gen.check({"answers": t["answers"], "direction": t["task"], "spaces": lesson["spaces"]}, r) for t, r in zip(tasks, replies)]


class Tally:
    """Errors and right answers by (which LoRA, what the task needs)."""

    def __init__(self, model, budget: int):
        self.model, self.budget = model, 4 * budget  # nothing is kept for a backward pass here, so more fits
        self.errors, self.right, self.odds = defaultdict(list), defaultdict(list), defaultdict(list)

    def measure(self, name: str, adapter, encoded: list) -> None:
        self.model.adapter = adapter
        for part in passes(encoded, self.budget):
            errors, odds = task_losses(self.model, part)
            self.odds[name] += odds.tolist()
            for (_, _, kind, _), error in zip(part, errors.tolist()):
                self.errors[f"{name}/{group_of(kind)}"].append(error)
        self.model.adapter = None

    def ask(self, name: str, adapter, lesson: dict) -> None:
        self.model.adapter = adapter
        for group in GROUPS:
            tasks = [t for t in lesson["tasks"] if t["task"] != "text" and group_of(t["task"]) == group]
            if tasks:
                self.right[f"{name}/{group}"] += grade(self.model, lesson, tasks)
        self.model.adapter = None

    def result(self) -> dict:
        return {"loss": {k: mean(v) for k, v in self.errors.items()}, "correct": {k: mean(v) for k, v in self.right.items()},
                "questions": {k: len(v) for k, v in self.right.items()}}


def score_start(model, lessons: list[dict], budget: int) -> dict:
    """The starting model with no LoRA. It never changes, so once per run is enough."""
    import torch

    tally = Tally(model, budget)
    with torch.no_grad():
        for lesson in lessons:
            tally.measure("none", None, encode(model, lesson))
            tally.ask("none", None, lesson)
    return tally.result()


def score(model, head, singles: list[dict], pairs: list[tuple[dict, dict]], budget: int, start: dict) -> dict:
    import torch

    head.eval()
    tally = Tally(model, budget)
    lessons = singles + [lesson for pair in pairs for lesson in pair]
    with torch.no_grad():
        adapters = [model.write(head, lesson["document"]) for lesson in lessons]
        for i, lesson in enumerate(lessons):
            encoded = encode(model, lesson)
            tally.measure("right", adapters[i], encoded)
            tally.measure("wrong", adapters[(i + 2) % len(lessons)], encoded)  # two along, so never its own twin
            tally.ask("right", adapters[i], lesson)
        for n, (first, second) in enumerate(pairs):
            one, two = adapters[len(singles) + 2 * n], adapters[len(singles) + 2 * n + 1]
            for lesson, other, own, twin in ((first, second, one, two), (second, first, two, one)):
                encoded = encode(model, {**lesson, "tasks": differing(lesson, other) + differing(lesson, other, "to_language_words_given")})
                tally.measure("own rule", own, encoded)
                tally.measure("twin's rule", twin, encoded)
    head.train()
    result = tally.result()
    scores = {key: {**start[key], **result[key]} for key in result}
    own, twin = tally.odds["own rule"], tally.odds["twin's rule"]
    scores["fork"] = mean([odds > 0 for odds in own] + [odds < 0 for odds in twin])  # each LoRA should choose its own language's next word
    return scores


def baseline(model, lessons: list[dict]) -> dict:
    """The starting model with the whole document in its prompt, reasoning as it was trained to."""
    right = defaultdict(list)
    for lesson in lessons:
        tasks = [t for t in lesson["tasks"] if t["task"] in TRANSLATION]
        prompts = []
        for task in tasks:
            question = task["prompt"].replace(gen.CLOSED_BOOK, "Work it out step by step, then give only the translation inside <answer></answer>.")
            prompts.append(f"Below is a short grammar of {lesson['language']}, an invented language, followed by a glossary and example sentences.\n\n{lesson['document']}\n\n{question}")
        replies = model.generate(prompts, max_new_tokens=1024, batch_size=8, thinking=True, temperature=0.6)
        for task, reply in zip(tasks, replies):
            final = reply.rsplit("</think>", 1)[-1]
            right[task["task"]].append(gen.check({"answers": task["answers"], "direction": task["task"], "spaces": lesson["spaces"]}, final))
            right["all"].append(right[task["task"]][-1])
        print(f"{lesson['language']}: {mean(right['all']):.1%} right so far over {len(right['all'])} questions", flush=True)
    return {"correct": {k: mean(v) for k, v in right.items()}, "questions": len(right["all"])}


# the run

class StopRequest:
    """Ctrl+C finishes the step and saves; a second one stops at once."""

    def __init__(self):
        self.asked = False
        self.before = {number: signal.signal(number, self) for number in (signal.SIGINT, signal.SIGTERM)}

    def __call__(self, number, frame) -> None:
        if self.asked:
            raise KeyboardInterrupt
        self.asked = True
        print("\nStopping after this step. Press Ctrl+C again to stop now without saving.", flush=True)

    def undo(self) -> None:
        for number, handler in self.before.items():
            signal.signal(number, handler)


def latest_checkpoint(out: Path) -> Path | None:
    done = [p for p in (out / "checkpoints").glob("step_*") if (p / "state.json").exists()]
    return max(done, key=step_of) if done else None


def step_of(folder: Path) -> int:
    return int(folder.name.split("_")[1])


def save_checkpoint(out: Path, step: int, draws: int, head, optimizer, model_name: str, keep: int) -> None:
    import shutil

    import torch

    folder = out / "checkpoints" / f"step_{step}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), folder / "head.pt")
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    state = {"step": step, "draws": draws, "model": model_name, "head": head.config}
    (folder / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")  # last, so a folder with it is complete
    for old in sorted((out / "checkpoints").glob("step_*"), key=step_of)[:-keep]:
        shutil.rmtree(old)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.device == "cuda":
        from . import gpus

        gpus.select(args.gpu)
    import torch

    from .head import AdaptedModel

    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    options, scripts = lesson_options(args), script_choices(args.scripts)
    args.out.mkdir(parents=True, exist_ok=True)
    print("Loading the starting model and making the scoring languages", flush=True)
    model = AdaptedModel(args.model, args.device, dtype)
    singles, pairs = scoring_languages(args, options, scripts)
    if args.baseline:
        result = baseline(model, singles + [lesson for pair in pairs for lesson in pair])
        (args.out / "baseline.json").write_text(json.dumps({"model": args.model, **result}, indent=2), encoding="utf-8")
        print(f"With the document in its prompt the starting model gets {result['correct']['all']:.1%} of {result['questions']} questions. That is the score to beat.")
        return

    head = model.new_head(rank=args.rank, width=args.width, depth=args.depth, rules=RULES if args.rules or args.read_first else None)
    optimizer = torch.optim.AdamW(head.groups(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)
    step = draws = 0
    resume = latest_checkpoint(args.out)
    if resume:
        state = json.loads((resume / "state.json").read_text(encoding="utf-8"))
        if state["head"] != head.config or state["model"] != args.model:
            raise SystemExit(f"{resume} was trained with another model or head size. Use the same settings, or another --out.")
        head.load_state_dict(torch.load(resume / "head.pt", map_location=args.device, weights_only=True))
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location=args.device, weights_only=True))
        step, draws = state["step"], state["draws"]
        print(f"Carrying on from step {step}", flush=True)
    else:
        (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(f"The head has {sum(p.numel() for p in head.parameters()) / 1e6:.1f} million weights", flush=True)

    lessons = Lessons(TRAIN_SEED, options, scripts, args.twins, "train", args.fixed_languages)
    loader = draws_of(lessons, draws, args.workers)
    log = open(args.out / "metrics.jsonl", "a", encoding="utf-8")

    def record(**values) -> None:
        log.write(json.dumps(values) + "\n")
        log.flush()

    everyone = singles + [lesson for pair in pairs for lesson in pair]

    def report() -> None:
        result = score(model, head, singles, pairs, args.tokens_per_pass, start)
        if head.rules:
            result["rules"] = rules_named(model, head, everyone)
        record(step=step, score=result)
        loss, correct = result["loss"], result["correct"]
        print(f"== step {step}, new languages: {correct['right/language']:.1%} right, {correct['none/language']:.1%} without the LoRA | "
              f"only words needed {correct.get('right/words') or 0:.1%}, only grammar {correct.get('right/grammar') or 0:.1%} ({correct.get('none/grammar') or 0:.1%} without) | "
              f"loss right {loss['right/language']:.3f}, none {loss['none/language']:.3f}, wrong document {loss['wrong/language']:.3f} | "
              f"where twins part it takes its own way {result['fork']:.0%} of the time (50% is ignoring the document) | "
              f"English {correct.get('right/english') or 0:.1%} with, {correct.get('none/english') or 0:.1%} without"
              + (f" | rules named {result['rules']:.1%}" if head.rules else ""), flush=True)

    if args.read_first and not resume:
        reader = args.out / "reader.pt"
        if reader.exists():
            head.load_state_dict(torch.load(reader, map_location=args.device, weights_only=True))
        else:
            learn_to_read(args, model, head, optimizer, options, scripts, everyone, record)
            torch.save(head.state_dict(), reader)
        optimizer = torch.optim.AdamW(head.groups(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01)  # a new task: forget the old momentum
    if not resume:
        find_usual(args, model, head, options, scripts)
    start = score_start(model, everyone, args.tokens_per_pass)
    if not step:
        report()
    started, first, stop = time.time(), step, StopRequest()
    try:
        while not stop.asked and (not args.steps or step < args.steps):
            batch, skipped, began = [], 0, time.time()
            while len(batch) < args.languages_per_step:  # a twin pair always stays in one step
                found = next(loader)
                draws += 1
                for lesson in found:
                    if len(model.tok(lesson["document"])["input_ids"]) <= args.max_document:
                        batch.append(lesson)
                    else:
                        skipped += 1
            waited = time.time() - began
            losses = defaultdict(list)
            for lesson in batch:
                for kind, values in learn_from(model, head, lesson, encode(model, lesson), 1 / len(batch), args.tokens_per_pass, args.rules, args.fork).items():
                    losses[kind] += values
            norm = take_step(head, optimizer, args.lr * min(1.0, (step + 1) / max(1, args.warmup_steps)))
            step += 1
            overall = mean(v for kind, values in losses.items() if kind not in ("english", "rules", "fork") for v in values)
            record(step=step, loss=overall, by_task={k: mean(v) for k, v in losses.items()}, grad_norm=norm, languages=len(batch), too_long=skipped,
                   seconds=time.time() - began, waited_for_data=waited, minutes=(time.time() - started) / 60)
            if step % 10 == 0 or step - first <= 3:
                print(f"step {step} | loss {overall:.3f} | " + ", ".join(f"{k} {mean(v):.2f}" for k, v in sorted(losses.items()))
                      + f" | gnorm {norm:.2f} | {time.time() - began:.1f}s, {waited:.1f}s of it waiting for languages", flush=True)
            if step % args.save_every == 0 or step == args.steps or stop.asked:
                save_checkpoint(args.out, step, draws, head, optimizer, args.model, args.keep)
            if (step % args.score_every == 0 or step == args.steps) and not stop.asked:
                report()
        if stop.asked:
            print(f"Saved at step {step}. Run the same command to carry on.")
    finally:
        stop.undo()
        log.close()


if __name__ == "__main__":
    main()
