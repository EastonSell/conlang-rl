"""Plain English tasks with exact answers, mixed into the lessons so that learning a language does not cost the model its English.

These keep everyday skills in play: changing a sentence, reading a short text, sorting words by meaning, counting money. They cannot bring back
what a model has already lost; for that, mix in general-purpose data or the original model's own answers too."""
from __future__ import annotations

from .writing import world

LAST = 'Give only the answer inside <answer></answer>.'
NAMES = 'Ana Ben Carla David Elena Felix Grace Hugo Iris Jonas Kira Leo Maya Nils Olga Pablo Rosa Sam Tara Victor'.split()
KIND_NAMES = {'animal': 'an animal', 'bird': 'a bird', 'food': 'something to eat', 'clothing': 'something to wear', 'building': 'a building', 'vehicle': 'a vehicle',
              'body': 'a part of the body', 'person': 'a person', 'weapon': 'a weapon', 'furniture': 'a piece of furniture', 'event': 'an event', 'plant': 'a plant'}


def nouns(kind):
    return [n for n, (_, k) in world()['words']['nouns'].items() if k == kind]


def a(noun):
    return ('an ' if noun[0] in 'aeiou' and not noun.startswith('uni') else 'a ') + noun


def event(rng):
    """Who did what to what: (name, verb, object)."""
    verbs = world()['words']['verbs']
    kind = rng.choice(('tool', 'vessel', 'art', 'food', 'clothing'))
    verb = rng.choice([v for v in verbs if verbs[v]['frames'].get('object') == 'concrete'])
    return rng.choice(NAMES), verb, rng.choice(nouns(kind))


def change_sentence(rng):
    name, verb, thing = event(rng)
    third, past, doing = world()['words']['verbs'][verb]['forms']
    forms = {'in the past tense': f'{name} {past} the {thing}.', 'in the future, with "will"': f'{name} will {verb} the {thing}.',
             'as a yes/no question about the present': f'Does {name} {verb} the {thing}?', 'so that it says the opposite, with "does not"': f'{name} does not {verb} the {thing}.',
             'so that it is happening right now, with "is"': f'{name} is {doing} the {thing}.'}
    how, answer = rng.choice(list(forms.items()))
    return f'Rewrite this sentence {how}: {name} {third} the {thing}.', answer


def read_story(rng):
    people = rng.sample(NAMES, 3)
    places = rng.sample(nouns('building'), 3)
    things = rng.sample(nouns('vessel') + nouns('tool'), 3)
    verbs = rng.sample(['found', 'left', 'cleaned', 'sold', 'hid', 'carried', 'repaired', 'bought'], 3)
    lines = [f'{p} {v} {a(t)} in the {w}.' for p, v, t, w in zip(people, verbs, things, places)]
    i = rng.randrange(3)
    question, answer = rng.choice(((f'Who {verbs[i]} the {things[i]}?', people[i]), (f'Where was {people[i]}? Answer with "the" and the place.', f'the {places[i]}'),
                                   (f'Which thing was in the {places[i]}? Answer with one word.', things[i])))
    return ' '.join(lines) + ' ' + question, answer


def odd_one_out(rng):
    kind, other = rng.sample(list(KIND_NAMES), 2)
    while {kind, other} == {'animal', 'bird'}:
        kind, other = rng.sample(list(KIND_NAMES), 2)
    odd = rng.choice(nouns(other))
    words = rng.sample([n for n in nouns(kind) if n != odd], 3) + [odd]
    rng.shuffle(words)
    return f"Which of these is not {KIND_NAMES[kind]}: {', '.join(words)}?", odd


def which_is(rng):
    kind = rng.choice(list(KIND_NAMES))
    others = [k for k in KIND_NAMES if k != kind and {k, kind} != {'animal', 'bird'}]
    right = rng.choice(nouns(kind))
    words = [right] + [rng.choice(nouns(k)) for k in rng.sample(others, 3)]
    rng.shuffle(words)
    return f"Which of these is {KIND_NAMES[kind]}: {', '.join(words)}?", right


def sums(rng):
    name, thing = rng.choice(NAMES), rng.choice(nouns('food') + nouns('tool'))
    plural = world()['words']['nouns'][thing][0]
    first, second, price = rng.randint(3, 40), rng.randint(2, 30), rng.randint(2, 9)
    kind = rng.randrange(3)
    if kind == 0:
        return f'{name} has {first} {plural} and gets {second} more. How many {plural} does {name} have now? Answer with a number.', str(first + second)
    if kind == 1:
        total = first + second
        return f'{name} had {total} {plural} and gave away {second}. How many {plural} are left? Answer with a number.', str(first)
    return f'{name} buys {first} {plural} for {price} dollars each. How many dollars does {name} pay? Answer with a number.', str(first * price)


def order_words(rng):
    words = rng.sample(nouns(rng.choice(('animal', 'food', 'tool', 'building', 'person'))), 4)
    return f"Put these words in alphabetical order, separated by commas: {', '.join(words)}", ', '.join(sorted(words))


def plural_of(rng):
    table = world()['words']['nouns']
    odd = [n for n in table if table[n][0] != n + 's']
    noun = rng.choice(odd if rng.random() < 0.7 else list(table))
    return f'What is the plural of "{noun}"?', table[noun][0]


def english_task(rng):
    """{'prompt', 'answers'} for a random everyday task."""
    question, answer = rng.choice((change_sentence, read_story, odd_one_out, which_is, sums, order_words, plural_of))(rng)
    return {'prompt': f'{question}\n\n{LAST}', 'answers': [answer]}
