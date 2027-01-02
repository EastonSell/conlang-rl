"""Version two of the generator: every rule is stated, every sign is in the key, and the grader sees what matters."""
import json
import os
import random
import subprocess
import sys
import unicodedata

import pytest

from conlang_rl import conlang_gen2 as gen
from conlang_rl.plain_english import english_task
from conlang_rl.writing import Orthography, Word, world

LANGUAGES = range(20_000_000, 20_000_250)


def languages(size=1):
    for seed in LANGUAGES:
        try:
            yield gen.random_language(seed, size=size)
        except gen.Exhausted:
            pass


# the grader

@pytest.mark.parametrize('one, other', [
    ('ka\u0304\u0301ta', 'ka\u0304ta'), ('k\u0254\u0300', 'k\u0254\u0301'), ('kr\u0329ta', 'krta'), ('\u0915\u0941', '\u0915\u0947'),
    ('\u0915', '\u0915\u094d'), ('\u0e01\u0e34', '\u0e01\u0e38'), ('k\u02b0a', 'kha'), ('𑀓𑀺', '𑀓𑀼'), ('か', 'が'), ('BALAM-ma', 'ba-la-ma')])
def test_grader_tells_apart(one, other):
    assert gen.normalize(one) != gen.normalize(other)


@pytest.mark.parametrize('one, other', [
    ('The dogs sleep.', 'the dogs sleep'), ("the king\u2019s dog", "the king's dog"), ('ka\u0301ta', 'k\u00e1ta'), ('שלום', 'שָׁלוֹם'), ('λογος', 'λογοσ'),
    ('𐤀𐤁𐤟𐤂', '𐤀𐤁 𐤂')])
def test_grader_forgives(one, other):
    assert gen.normalize(one) == gen.normalize(other)


def test_running_text_ignores_spaces():
    puzzle = {'answers': ['𓊪𓉔𓀀𓅱'], 'direction': 'to_language', 'spaces': False}
    assert gen.check(puzzle, '<answer>𓊪𓉔𓀀 𓅱</answer>')
    assert not gen.check(puzzle, '<answer>𓊪𓉔𓀀</answer>')


# the grammar text

def test_grammar_states_every_marker():
    for language in languages():
        text = '\n'.join(gen.sketch(language))
        for name, marker in language.markers.items():
            if name == 'number link' and not language.vocabulary.larger:
                continue
            if marker.form and marker.place != 'tone change':
                parts = [marker.form] if marker.place != 'vowel change' else [[v] for v in marker.form]
                for form in parts + ([marker.other] if marker.other else []):
                    assert language.show(form) in text, (language.seed, name, marker)


def test_twins_differ_only_where_they_should():
    found = 0
    for seed in range(21_000_000, 21_000_150):
        pair = gen.build_twins(seed)
        if not pair:
            continue
        found += 1
        assert pair[0]['english'] == pair[1]['english'] and not set(pair[0]['answers']) & set(pair[1]['answers'])
        documents = []
        for puzzle in pair:
            lines = puzzle['prompt'].split('\n')
            documents.append([x for x in lines if x.startswith('- ') and not x.startswith('- Writing') or x.startswith('Glossary')])
        changed = set(documents[0]) ^ set(documents[1])
        assert 1 <= len(changed) <= 8, (seed, pair[0]['twin_rule'], changed)
    assert found > 80


# commands and joined sentences

def test_english_commands_and_joined_sentences():
    king, cup, I = gen.Phrase('king', det='the'), gen.Phrase('cup', det='the'), gen.Phrase('I', det='')
    washed = gen.Clause(king, 'wash', cup, 'past', question=True)
    assert gen.english(gen.as_command(washed)) == 'Wash the cup.'
    assert gen.english(gen.as_command(gen.Clause(king, 'wash', cup, negated=True, oblique=('from', king)))) == 'Do not wash the cup from the king.'
    assert gen.english(gen.joined(washed, 'because', gen.Clause(I, 'sleep', None, 'future'))) == 'The king washed the cup because I will sleep.'
    assert gen.english(gen.joined(washed, 'when', gen.Clause(I, 'sleep', None, 'future'))) == 'The king washed the cup when I slept.'  # one tense


def test_joined_sentences_are_two_sentences_and_a_word():
    seen = set()
    for language in languages():
        rng = random.Random(language.seed)
        first, second = gen.random_simple_clause(rng, language), gen.random_simple_clause(rng, language)
        for link in gen.JOINING + gen.SUBORDINATING:
            both = gen.joined(first, link, second)
            order = gen.shown_order(rng, language, both)
            orders = order.split('/') if order else (None, None)
            one = gen.realize(language, gen.replace(both, then=None), orders[0])[0]
            two = gen.realize(language, both.then[1], orders[1])[0]
            word = [gen.Word(None, None, link, language.markers[link].form)]
            if link in gen.SUBORDINATING:
                two = word + two if language.subordinator == 'before' else two + word
                parts = two + one if language.subordinate_first else one + two
                seen.add((language.subordinator, language.subordinate_first))
            else:
                parts = one + word + two
            assert gen.speak(language, gen.realize(language, both, order)[0]) == gen.speak(language, parts)
    assert len(seen) == 4


def test_commands_leave_out_you_and_say_so():
    for language in languages():
        clause = gen.as_command(gen.random_simple_clause(random.Random(language.seed), language))
        if clause.tense != 'command':
            continue
        labels = [m[0] for w in gen.realize(language, clause)[0] for m in w.morphs]
        assert 'you' not in labels and not any(label.startswith('subject:') or label == 'object:you' for label in labels)
        assert ('command' in labels) == (language.command != 'none')


# puzzles

def test_every_sign_and_word_is_in_the_prompt():
    checked = 0
    for seed in range(22_000_000, 22_000_400):
        puzzle = gen.build_puzzle(seed, 'grammar', 'to_language')
        if not puzzle:
            continue
        before = puzzle['prompt'].rsplit('\n\nTranslate into', 1)[0]
        for answer in puzzle['answers'][:2]:
            if puzzle['script'] not in ('hangul', 'latin'):  # Hangul blocks are put together; Latin capitals start names
                missing = set(unicodedata.normalize('NFD', answer.rstrip('?'))) - set(unicodedata.normalize('NFD', before))
                assert not missing, (seed, puzzle['script'], missing)
        checked += 1
    assert checked > 350


def test_answers_are_accepted_and_puzzles_repeat():
    for seed in range(23_000_000, 23_000_060):
        for mode in ('grammar', 'olympiad'):
            puzzle = gen.build_puzzle(seed, mode)
            if puzzle:
                assert gen.build_puzzle(seed, mode) == puzzle
                assert all(gen.check(puzzle, f'x<answer>{a}</answer>') for a in puzzle['answers'])
                assert not gen.check(puzzle, '<answer>no</answer>')


def test_seeds_mean_the_same_in_another_process():
    """Python orders sets of words differently in every process, so rebuilding in this one proves too little."""
    code = ('import hashlib, json; from conlang_rl import conlang_gen2 as gen; '
            'made = [gen.build_puzzle(s, ("grammar", "olympiad")[s % 2]) for s in range(27_000_000, 27_000_150)] + [gen.build_lesson(s) for s in range(27_100_000, 27_100_010)]; '
            'print(hashlib.sha256(json.dumps(made, sort_keys=True).encode()).hexdigest())')
    seen = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, env={**os.environ, 'PYTHONHASHSEED': str(i)}).stdout for i in (1, 2, 3)}
    assert len(seen) == 1


def test_examples_show_every_fact_an_olympiad_puzzle_needs():
    done = 0
    for seed in range(24_000_000, 24_000_060):
        try:
            language = gen.random_language(seed)
        except gen.Exhausted:
            continue
        rng = gen.pick(seed, 'puzzle')
        target = gen.random_clause(rng, language)
        needed = gen.realize(language, target)[1]
        examples = gen.choose_examples(rng, language, target, needed, 'olympiad')
        if examples:
            shown = set()
            for clause, order in examples:
                shown |= gen.realize(language, clause, order)[1]
            assert needed <= shown
            done += 1
    assert done > 30


def test_every_script_writes_and_explains_itself():
    consonants, vowels = 'p t k b d m n s l r w j'.split(), 'a e i u'.split()
    for name in world()['scripts']:
        writing = Orthography(name, random.Random(1), consonants, vowels, [])
        word = Word('dog', 'animal', 'dog', [(s, '') for s in 'katim'])
        used = {}
        assert writing.spell(word, used)
        assert all(writing.key(used))


def test_every_historical_language_gives_a_puzzle():
    for entry in world()['languages']:
        if entry['historical']:
            assert any(gen.build_puzzle(seed, 'grammar', language=entry['name']) for seed in range(5)), entry['name']


def test_version_one_benchmark_stays_unseen():
    for seed in range(25_000_000, 25_000_300):
        puzzle = gen.build_puzzle(seed, 'grammar')
        if puzzle and puzzle['split'] == 'train':
            order = 'free' if puzzle['typology']['free_order'] else puzzle['typology']['order']
            assert (order, puzzle['typology']['case']) not in gen.HELD_OUT_ORDERS


# lessons

def test_lessons():
    for seed in range(26_000_000, 26_000_015):
        lesson = gen.build_lesson(seed)
        if not lesson:
            continue
        assert 'Glossary' in lesson['document'] and len(lesson['tasks']) >= 20
        for task in lesson['tasks']:
            if task['task'] == 'text':
                assert task['text']
            else:
                assert task['answers'] and '<answer>' in task['prompt']
                assert 'Grammar of' not in task['prompt']  # closed book


def test_twin_lessons_test_the_rule_that_differs():
    made = 0
    for seed in range(28_000_000, 28_000_060):
        pair = gen.build_twin_lessons(seed, tasks=12, size=1)
        if not pair:
            continue
        made += 1
        answers = [{t['english']: set(t['answers']) for t in lesson['tasks'] if t['task'].startswith('to_language')} for lesson in pair]
        opposed = [e for e in answers[0] if e in answers[1] and not answers[0][e] & answers[1][e]]
        assert len(opposed) >= 4 and len(pair[0]['tasks']) == len(pair[1]['tasks']) <= 12
        for lesson in pair:  # every sign an answer needs is in its document
            if lesson['script'] not in ('latin', 'hangul'):
                known = set(unicodedata.normalize('NFD', lesson['document']))
                for task in lesson['tasks'][-lesson['contrasts']:]:
                    assert not set(unicodedata.normalize('NFD', task['text'].rstrip('?'))) - known, (seed, lesson['script'], task['english'])
    assert made > 35


def test_twins_never_crash():
    for seed in range(29_000_000, 29_000_600):
        gen.build_twins(seed)


def test_plain_english_answers():
    rng = random.Random(0)
    for _ in range(500):
        task = english_task(rng)
        assert task['answers'][0] and task['prompt']


# the RL trainer's stream

def test_the_stream_gives_training_puzzles_of_every_kind_and_resumes():
    from conlang_rl.puzzles import WidePuzzleStream

    stream = WidePuzzleStream(length=len, room=6000)
    first = [stream.build(bucket) for bucket in stream.base]
    assert {p['bucket'][1] for p in first} == set(gen.script_groups())
    assert all(len(p['prompt']) <= 6000 and p['answers'] for p in first)
    saved = json.loads(json.dumps(stream.state_dict()))
    after = stream.sample(10)
    again = WidePuzzleStream(length=len, room=6000)
    again.load_state_dict(saved)
    assert again.sample(10) == after


def test_the_rl_trainer_grades_marks_and_spaces_as_version_two_does():
    from conlang_rl.grading import grade
    from conlang_rl.puzzles import WidePuzzleStream
    from conlang_rl.train import how_to_compare

    assert how_to_compare({'answers': ['x']}) == {}  # version one's grader stays as it was
    stream, lost = WidePuzzleStream(), 0
    for puzzle in stream.sample(150):
        right, compare = puzzle['answers'][0], how_to_compare(puzzle)
        assert grade(f'<think>hm</think>So <answer> {right} </answer>', puzzle['answers'], **compare).correct
        if not puzzle['spaces']:
            assert grade('<answer>' + ' '.join(right) + '</answer>', puzzle['answers'], **compare).correct
        bare = ''.join(c for c in unicodedata.normalize('NFD', right) if not unicodedata.category(c).startswith('M'))
        if bare != unicodedata.normalize('NFD', right) and puzzle['bucket'][1] in ('alphabet', 'abugida', 'latin', 'syllabary'):
            lost += 1
            assert not grade(f'<answer>{bare}</answer>', puzzle['answers'], **compare).correct
    assert lost > 10
# lessons

def test_given_words_do_not_give_away_the_grammar():
    """Twins differ in one rule. If it shows in the prompt of a task, the adapter has nothing to add."""
    compared = 0
    for seed in range(28_200_000, 28_200_120):
        pair = gen.build_twin_lessons(seed, tasks=8, size=1, script='latin', mix={'to_language_words_given': 1})
        for one, two in zip(*(lesson['tasks'] for lesson in pair)) if pair else []:
            if one['task'].endswith('_words_given') and one['english'] == two['english'] and not set(one['answers']) & set(two['answers']):
                assert one['prompt'] == two['prompt']
                compared += 1
    assert compared > 200


def test_tasks_that_need_only_the_words_or_only_the_grammar():
    kinds = set()
    for seed in range(28_000_000, 28_000_040):
        lesson = gen.build_lesson(seed, size=1, mix={'words': 1, 'to_language_words_given': 1, 'to_english_words_given': 1, 'to_language': 1}, tasks=8)
        for task in lesson['tasks'] if lesson else []:
            kinds.add(task['task'])
            assert ('\nWords: ' in task['prompt']) == task['task'].endswith('_words_given')
            if task['task'] == 'words':
                glossary = next(line for line in lesson['document'].split('\n') if line.startswith('Glossary'))
                for name, form in zip(task['english'].split(', '), task['text'].split(', ')):
                    assert f'{name} = ' in glossary and form in glossary.split(f'{name} = ', 1)[1].split(', ')[0], (seed, name, form)
            assert lesson['document'] not in task['prompt']
    assert kinds == {'words', 'to_language', 'to_language_words_given', 'to_english_words_given'}
