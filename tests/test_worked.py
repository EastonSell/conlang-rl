"""Worked solutions: right by the benchmark's checker, and argued only from what the prompt shows."""
import json
import random
import re

import pytest

from conlang_rl import conlang_gen as gen
from conlang_rl import worked
from conlang_rl.grading import grade
from conlang_rl.puzzles import BUCKETS, bucket_name

FIRST = 7_000_000
CITED = re.compile(r"#(\d+) ([a-z]+)")


def solutions(bucket, count, first=FIRST):
    mode, script, direction = bucket
    out, seed = [], first
    while len(out) < count:
        s = worked.solve(seed, mode, direction, script)
        seed += 1
        if s:
            out.append(s)
    return out


@pytest.fixture(scope="module")
def solved():
    return {b: solutions(b, 25) for b in BUCKETS}


def test_annotated_sentences_match_the_generator():
    checked = 0
    for seed in range(400):
        rng = random.Random(seed)
        try:
            language = gen.random_language(rng)
        except gen.Exhausted:
            continue
        vocabulary = gen.random_vocabulary(rng)
        for _ in range(10):
            clause = gen.random_clause(rng, language, vocabulary)
            order = gen.shown_order(rng, language, clause)
            sentence = worked.annotate(language, clause, order)
            assert (sentence.text, sentence.atoms) == gen.realize(language, clause, order)
            checked += 1
    assert checked > 3000


@pytest.mark.parametrize("bucket", BUCKETS, ids=bucket_name)
def test_solution_belongs_to_the_generators_puzzle(solved, bucket):
    mode, script, direction = bucket
    for s in solved[bucket]:
        assert s["puzzle"] == gen.build_puzzle(s["puzzle"]["seed"], mode, direction, script)


@pytest.mark.parametrize("bucket", BUCKETS, ids=bucket_name)
def test_completion_is_graded_right(solved, bucket):
    for s in solved[bucket]:
        g = grade(s["completion"], s["puzzle"]["answers"])
        assert g.correct and g.closed


@pytest.mark.parametrize("bucket", [b for b in BUCKETS if b[0] == "olympiad"], ids=bucket_name)
def test_every_fact_the_answer_needs_is_cited_from_an_example_that_shows_it(solved, bucket):
    for s in solved[bucket]:
        _, language, _, _, target, order = gen.draw(s["puzzle"]["seed"], bucket[2], bucket[1])
        needed = gen.realize(language, target, order)[1]
        assert set(s["evidence"]) == needed
        for atom, numbers in s["evidence"].items():
            assert numbers
            for n in numbers:
                assert atom in gen.realize(language, *s["examples"][n - 1])[1]
                assert f"#{n}" in s["reasoning"]


@pytest.mark.parametrize("bucket", [b for b in BUCKETS if b[0] == "olympiad"], ids=bucket_name)
def test_every_cited_word_is_in_the_sentence_it_is_cited_from(solved, bucket):
    for s in solved[bucket]:
        shown = {int(n): text for n, text in re.findall(r"^(\d+)\. (.*) = ", s["puzzle"]["prompt"], re.M)}
        cited = CITED.findall(s["reasoning"])
        assert cited
        for n, word in cited:
            assert word in re.findall(r"[a-z]+", shown[int(n)]), (n, word)


@pytest.mark.parametrize("bucket", [b for b in BUCKETS if b[0] == "grammar"], ids=bucket_name)
def test_grammar_solutions_use_only_forms_in_the_prompt(solved, bucket):
    for s in solved[bucket]:
        assert s["forms"]
        for form in s["forms"]:
            assert form in s["puzzle"]["prompt"]


def test_noun_class_is_only_claimed_when_the_examples_connect_it():
    # dog and king share marker a; king alone shows b; cat shows only c
    seen = [("dog", "a", 1), ("king", "a", 2), ("king", "b", 3), ("cat", "c", 4)]
    assert worked.class_link(seen, "king", "b") == [("king", "b", 3)]
    assert worked.class_link(seen, "dog", "b") == [("dog", "a", 1), ("king", "a", 2), ("king", "b", 3)]
    assert worked.class_link(seen, "cat", "b") is None


def test_writer_covers_every_bucket_and_never_a_test_language(tmp_path):
    out = tmp_path / "worked.jsonl"
    worked.main(["--count", "24", "--start", str(FIRST), "--workers", "2", "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 24 == len({r["id"] for r in rows})
    assert {(r["mode"], r["script"], r["direction"]) for r in rows} == set(BUCKETS)
    for r in rows:
        puzzle = gen.build_puzzle(r["seed"], r["mode"], r["direction"], r["script"])
        assert puzzle["split"] == "train" and puzzle["prompt"] == r["prompt"]
        assert grade(r["completion"], puzzle["answers"]).correct


def test_writer_refuses_to_overwrite(tmp_path):
    out = tmp_path / "worked.jsonl"
    out.write_text("keep me", encoding="utf-8")
    with pytest.raises(SystemExit):
        worked.main(["--count", "12", "--out", str(out)])
    assert out.read_text(encoding="utf-8") == "keep me"


def test_a_marker_is_not_argued_from_the_only_word_that_shows_its_root():
    # #6 nevi is the only word with 'ne' (horse) and with '-vi'; '-vu' on another noun separates them
    s = worked.solve(7_000_003, "olympiad", "to_language")
    line = next(x for x in s["reasoning"].splitlines() if "suffix -vi:" in x)
    assert re.search(r"after other vowels is #\d+ [a-z]+vu ", line), line


@pytest.mark.parametrize("bucket", [b for b in BUCKETS if b[0] == "olympiad"], ids=bucket_name)
def test_every_affix_is_supported_by_a_second_word(solved, bucket):
    for s in solved[bucket]:
        for line in s["reasoning"].splitlines():
            if line.startswith("- ") and ("prefix " in line or "suffix -" in line) and " = " in line and ": #" in line:
                assert len({word for _, word in CITED.findall(line)}) >= 2, line


@pytest.mark.parametrize("bucket", [b for b in BUCKETS if b[1] != "latin" and b[2] == "to_english"], ids=bucket_name)
def test_vowels_are_not_given_before_they_are_worked_out(solved, bucket):
    for s in solved[bucket]:
        _, language, _, _, target, order = gen.draw(s["puzzle"]["seed"], bucket[2], bucket[1])
        before = re.split(r"^What the ", s["reasoning"], flags=re.M)[0]  # spelling out the letters, before any evidence
        for word in gen.realize(language, target, order)[0].split():
            if len(word) > 1:  # single letters are the consonants themselves
                assert word not in re.findall("[a-z]+", before.split("Its consonants:")[1])
