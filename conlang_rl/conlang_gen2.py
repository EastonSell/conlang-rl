"""Version two of the invented-language generator: wider grammar, real sound systems, ninety scripts, a real dictionary.

Languages come from two places. `real` takes one of 1,118 documented languages, 29 of them historical, and uses its
recorded sounds and grammar with invented words; what nobody recorded is filled in at random. `wild` sets every knob at
random, so it also reaches combinations no known language has.

Four commands, all endless and all with exact answers:

    python -m conlang_rl.conlang_gen2 sample --seed 3 --script hieroglyphs     one puzzle, as in version one
    python -m conlang_rl.conlang_gen2 build --count 1000 --out puzzles.jsonl   many puzzles
    python -m conlang_rl.conlang_gen2 lessons --count 100 --out lessons.jsonl  one language per line: a document that
        describes it, and closed-book tasks that do not show the grammar. This is the data for a network that reads the
        document and writes an adapter
    python -m conlang_rl.conlang_gen2 selftest

Sounds and grammar: PHOIBLE, Grambank and WALS Online (all CC BY 4.0; see V2.md). Words: chosen from WordNet 3.0.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import re
import time
import unicodedata

from .writing import (FRONT, LABIAL, NASAL, RULERS, SONORANT, TONES, WOMEN, Orthography, Word, fits, has, ipa, plain_label, world)

ORDERS = ('SOV', 'SVO', 'VSO', 'VOS', 'OVS', 'OSV')
SIDES = ('before', 'after')
# What each part of the grammar may be. A `real` language overrides these with what was recorded for it.
KNOBS = {
    'order': ORDERS, 'free_order': (False, False, False, False, True),
    'adjective': SIDES, 'numeral': SIDES, 'demonstrative': SIDES, 'possessor': SIDES, 'relative': SIDES, 'relativizer': SIDES, 'adposition': SIDES,
    'oblique': ('start', 'before verb', 'after verb', 'end'),
    'case': ('none', 'none', 'accusative', 'accusative', 'ergative', 'ergative', 'tripartite', 'marked nominative', 'active', 'split'),
    'case_place': ('suffix', 'suffix', 'suffix', 'prefix', 'after', 'before'), 'definite_objects_only': (False, False, False, True),
    'oblique_case': (False, True),
    'plural': ('suffix', 'suffix', 'prefix', 'before', 'after', 'first syllable copied', 'full copy', 'vowel change', 'tone change', 'infix',
               'both sides', 'none'),
    'dual': (False, False, True), 'few': (False, False, False, True),
    'definite': ('none', 'prefix', 'suffix', 'before', 'after'),
    'gender': ('none', 'none', 'sex', 'animacy', 'arbitrary'), 'many_classes': (False, False, True), 'concord': (False, True),
    'class_prefix': (False, False, False, True), 'classifiers': (False, False, True),
    'base': (10, 10, 10, 20, 20, 5, 12, 'few'), 'big_first': (True, True, False), 'number_link': (False, False, True),
    'past': ('suffix', 'suffix', 'prefix', 'before', 'after', 'vowel change', 'tone change', 'infix', 'both sides', 'first syllable copied', 'none'),
    'future': ('suffix', 'suffix', 'prefix', 'before', 'after', 'infix', 'none'),
    'remote': (False, False, True), 'ongoing': (False, True), 'evidential': (False, False, True),
    'evidential_place': ('suffix', 'prefix', 'start', 'end'),
    'negation': ('before', 'after', 'prefix', 'suffix', 'both sides', 'start', 'end', 'infix'),
    'subject_index': ('none', 'none', 'suffix', 'prefix'), 'object_index': ('none', 'none', 'none', 'suffix', 'prefix'),
    'index_kind': ('person', 'person', 'number', 'class'), 'index_alignment': ('accusative', 'accusative', 'ergative'),
    'clusive': (False, False, True), 'drop': (False, True), 'incorporation': (False, False, False, True),
    'possession': ('owner suffix', 'owner prefix', 'head suffix', 'head prefix', 'word', 'none'), 'own': ('none', 'suffix', 'prefix'),
    'question': ('start', 'end', 'second', 'verb suffix', 'verb first', 'none'), 'copula': ('verb', 'zero'),
    'syllables': ('simple', 'moderate', 'moderate', 'complex'),
    'command': ('none', 'suffix', 'suffix', 'prefix', 'before', 'after'), 'subordinator': SIDES, 'subordinate_first': (False, False, True),
}
JOINING, SUBORDINATING = ('and', 'but'), ('because', 'when', 'if')
HELD_OUT_ORDERS = {('OSV', 'ergative'), ('VOS', 'accusative'), ('OVS', 'none')}  # version one's test split, and so the Kaggle benchmark's
HELD_OUT_SCRIPTS = {'glagolitic', 'syriac', 'kharoshthi', 'cypriot', 'anatolian hieroglyphs', 'alchemical'}  # one of each kind
HELD_OUT_FAMILIES = 10  # one family in this many
ROLES = {'in': 'place', 'from': 'place', 'with': 'tool', 'for': 'living', 'to': 'living'}
LIVING = ('person', 'animal', 'bird')
CATEGORIES = {
    'living': LIVING, 'food': ('food',), 'tool': ('tool', 'weapon'), 'concrete': ('tool', 'vessel', 'clothing', 'art', 'weapon', 'food', 'furniture'),
    'abstract': ('idea', 'writing'), 'place': ('building', 'landform', 'water', 'vehicle')}
PRONOUNS = {'I': ('I', 'me', 'my'), 'we': ('we', 'us', 'our'), 'you': ('you', 'you', 'your'), 'you and I': ('you and I', 'you and me', 'our'),
            'they and I': ('they and I', 'them and me', 'our')}
UNITS = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split()
TENS = 'x x twenty thirty forty fifty sixty seventy eighty ninety'.split()
VOICING = (('p', 'b'), ('t', 'd'), ('k', 'ɡ'), ('q', 'ɢ'), ('ʈ', 'ɖ'), ('c', 'ɟ'), ('s', 'z'), ('f', 'v'), ('ʃ', 'ʒ'), ('tʃ', 'dʒ'), ('ts', 'dz'))
MIN_EXAMPLES, MAX_EXAMPLES, OVERLAP = 8, 16, 0.6  # for puzzles that give only examples; as in version one
ANSWER = re.compile(r'<answer>(.*?)</answer>', re.S)
CLOSED_BOOK = 'Give only the answer inside <answer></answer>.'


class Exhausted(Exception):
    """This seed cannot give a language or puzzle; try the next."""


# meanings

@dataclass(frozen=True)
class Relative:
    verb: str
    other: Phrase
    head_role: str  # subject | object: what the described noun does in the clause
    tense: str


@dataclass(frozen=True)
class Phrase:
    noun: str  # an English noun, or a key of PRONOUNS
    plural: bool = False
    det: str = 'a'  # a | the | this | that; '' when possessed or a pronoun
    adjective: str | None = None
    count: int | None = None  # implies plural
    few: bool = False  # implies plural
    possessor: Phrase | None = None
    relative: Relative | None = None


@dataclass(frozen=True)
class Clause:
    subject: Phrase
    verb: str  # 'be' takes an adjective or an indefinite phrase as its object
    object: Phrase | str | None
    tense: str = 'present'  # present | past | yesterday | long ago | future | command (its subject is "you")
    negated: bool = False
    question: bool = False  # never negated
    ongoing: bool = False
    source: str = ''  # '' | they say | it seems
    oblique: tuple | None = None  # (role, Phrase)
    then: tuple | None = None  # (and | but | because | when | if, Clause)


def is_pronoun(phrase):
    return phrase.noun in PRONOUNS


def simple(phrase):
    return not (phrase.adjective or phrase.count or phrase.few or phrase.possessor or phrase.relative)


# languages

@dataclass(frozen=True)
class Marker:
    place: str
    form: tuple  # sounds, for words and affixes; vowels for a vowel change; (tone,) for a tone change
    other: tuple = ()  # the second half when it goes on both sides


def pick(seed, *parts):
    """A random generator of its own for one decision, so changing one rule leaves every other form as it was."""
    return random.Random(':'.join(str(p) for p in (seed, *parts)))


class Language:
    def __init__(self, seed, knobs, consonants, vowels, tones, script, vocabulary, origin=None):
        self.seed, self.origin, self.vocabulary = seed, origin, vocabulary
        self.knobs = knobs
        for name, value in knobs.items():
            setattr(self, name, value)
        self.consonants, self.vowels, self.tones = consonants, vowels, tones
        self.memo = None  # finished phrases and verbs by what they say, while `ambiguous` tries many clauses that share them
        self.settle()
        self.writing = Orthography(script, pick(seed, 'script'), consonants, vowels, tones, loss=self.syllables != 'complex')
        self.script = script
        self.set_sound_rules(pick(seed, 'sound rules'))
        self.make_words()

    def settle(self):
        """Settle knobs that depend on each other."""
        tonal = len(self.tones) > 1
        for name in ('plural', 'past', 'future', 'negation'):
            if getattr(self, name) == 'tone change' and not tonal:
                setattr(self, name, 'suffix')
        if self.negation == 'infix' and 'infix' in (self.past, self.future):
            self.negation = 'prefix'  # one infix to a word
        if self.free_order and self.case == 'none':
            self.free_order = False
        if self.definite == 'none':
            self.incorporation = self.definite_objects_only = False
        if self.gender == 'none':
            self.concord = self.class_prefix = False
        if self.index_kind == 'class' and self.gender == 'none' or self.index_kind == 'number' and self.plural == 'none':
            self.index_kind = 'person'
        if 'none' in (self.subject_index, self.object_index):
            self.index_alignment = 'accusative'
        if self.case_place == 'tone change':
            self.case_place = 'suffix'
        if self.plural == 'none':
            self.dual = False
        self.classes = {'none': 1, 'sex': 3 if self.many_classes else 2, 'animacy': 2}.get(self.gender) or (5 if self.many_classes else 3)
        self.pronouns = ('I', 'you', 'you and I', 'they and I') if self.clusive else ('I', 'we', 'you')
        self.shows_person = self.index_kind == 'person' and self.subject_index != 'none'
        self.tenses = ['present'] + ([] if self.past == 'none' else ['yesterday', 'long ago'] if self.remote else ['past']) \
            + ([] if self.future == 'none' else ['future'])
        tells_apart = self.case != 'none' or self.order in ('SVO', 'OVS')
        self.relatives = tells_apart and not self.free_order

    def set_sound_rules(self, rng):
        voiced = {a: b for a, b in VOICING if a in self.consonants and b in self.consonants}
        glide = next((s for s in ('j', 'w') if s in self.consonants), None)
        self.voiced = voiced
        self.glide = glide
        self.epenthetic = rng.choice(self.vowels)
        self.rules = {
            'VV': rng.choice((None, 'delete') + (('glide',) if glide else ())),
            'stop V': rng.choice((None, 'voice')) if len(voiced) >= 2 else None,
            'CC': rng.choice((None, 'insert', 'insert'))}
        self.nasals = None
        labials = [s for s in self.consonants if has(s, LABIAL) and not has(s, SONORANT)]
        if 'n' in self.consonants and 'm' in self.consonants and labials and rng.random() < 0.4:
            self.nasals = labials
        self.harmony = None
        low = [(a, b) for a in ('a', 'ɑ', 'o', 'ɔ') for b in ('e', 'ɛ', 'æ', 'ø') if a in self.vowels and b in self.vowels]
        high = [(a, b) for a in ('u', 'ɯ', 'ʊ', 'ɨ') for b in ('i', 'y', 'ɪ') if a in self.vowels and b in self.vowels]
        if low and high and rng.random() < 0.4:
            self.harmony = {'A': low[0], 'I': high[0]}

    # making forms

    def syllable(self, rng, shape):
        out = []
        obstruents = [c for c in self.consonants if not has(c, SONORANT)] or self.consonants
        sonorants = [c for c in self.consonants if has(c, SONORANT) and not has(c, NASAL)] or self.consonants
        for i, slot in enumerate(shape):
            if slot == 'V':
                out.append((rng.choice(self.vowels), rng.choice(self.tones) if self.tones else ''))
            elif shape[i:i + 2] == 'CC':
                out.append((rng.choice(obstruents if i == 0 else sonorants), ''))
            elif i and shape[i - 1] == 'C':
                out.append((rng.choice(sonorants if i == 1 else obstruents), ''))
            else:
                out.append((rng.choice(self.consonants), ''))
        return out

    def unique(self, rng, make, least=2):
        """A new form that nothing else in the language has, also as written while the script allows that."""
        for attempt in range(3000):
            form = tuple(make(rng))
            spoken = ipa(form)
            plain = [(s, t) for s, t in form if s not in 'AI']
            written = self.writing.sounds(plain, {}) if plain and self.writing.type != 'morphemes' else spoken
            if spoken in self.used or len(form) < least or (written in self.written or not written) and attempt < 300:
                continue
            self.used.add(spoken)
            self.written.add(written)
            return form
        raise Exhausted

    def word_maker(self, syllables):
        shapes = {'simple': ('CV', 'CV', 'CV', 'V'), 'moderate': ('CV', 'CV', 'CVC', 'CVC', 'V'), 'complex': ('CV', 'CVC', 'CCV', 'CCVC', 'CVCC')}[self.syllables]

        def make(rng):
            return [s for _ in range(rng.choice(syllables)) for s in self.syllable(rng, rng.choice(shapes))]
        return make

    def affix_maker(self, infix=False):
        def make(rng):
            form = self.syllable(rng, 'VC' if infix else rng.choice(('CV', 'CV', 'VC')))
            if self.harmony:
                form = [(rng.choice('AI'), t) if s in self.vowels else (s, t) for s, t in form]
            return form
        return make

    def make_words(self):
        self.used, self.written, self.roots, self.irregular, self.markers, self.class_of = set(), set(), {}, {}, {}, {}
        seed, vocabulary = self.seed, self.vocabulary
        if self.writing.type == 'maya':
            self.writing.logograms = {w for w in vocabulary.lemmas() if pick(seed, 'glyph', w).random() < self.writing.word_share}
        self.name = plain_name(self.syllable(pick(seed, 'name'), 'CVC') + self.syllable(pick(seed, 'name 2'), 'CV')).capitalize()
        for lemma in vocabulary.lemmas():
            self.roots[lemma] = self.unique(pick(seed, 'root', lemma), self.word_maker((1, 2, 2, 3) if len(vocabulary.lemmas()) > 60 else (1, 2, 2)))
        for noun in vocabulary.nouns:
            kind = world()['words']['nouns'][noun][1]
            if self.gender == 'sex':
                men = RULERS | set('man husband father brother son uncle boy monk wizard waiter actor salesman fisherman cowboy bull rooster'.split())
                choice = 1 if noun in WOMEN | {'hen', 'cow'} else 0 if noun in men else pick(seed, 'class', noun).randrange(self.classes)
            elif self.gender == 'animacy':
                choice = 0 if kind in LIVING else 1
            else:
                choice = pick(seed, 'class', noun).randrange(self.classes)
            self.class_of[noun] = choice
        rng = pick(seed, 'irregular')
        if rng.random() < 0.5:
            if self.plural != 'none':
                for noun in rng.sample(vocabulary.nouns, 2):
                    self.irregular[(noun, 'plural')] = self.unique(rng, self.word_maker((1, 2)))
            if 'past' in self.tenses:
                verb = rng.choice(vocabulary.verbs)
                self.irregular[(verb, 'past')] = self.unique(rng, self.word_maker((1, 2)))
        for name in self.pronouns:
            self.roots[name] = self.unique(pick(seed, 'root', name), self.word_maker((1,)), least=1)
        for number in self.number_words():
            self.roots[f'#{number}'] = self.unique(pick(seed, 'root', number), self.word_maker((1, 2)))
        self.make_markers()

    def number_words(self):
        """The numbers that have a word of their own and are used in this vocabulary."""
        units = set(self.vocabulary.units)
        if self.base == 20:
            units.add(10)
        return sorted(units | (set() if self.base == 'few' else {self.base}))

    def add(self, name, place):
        rng = pick(self.seed, 'marker', name)
        if place in SIDES + ('start', 'end', 'second', 'word'):
            marker = Marker(place, self.unique(rng, self.word_maker((1,))))
        elif place == 'vowel change':
            marker = Marker(place, self.unique(rng, self.vowel_pattern, least=1))
        elif place == 'tone change':
            marker = Marker(place, (rng.choice(self.tones),))
        elif place in ('full copy', 'first syllable copied'):
            marker = Marker(place, ())
        elif place == 'both sides':
            marker = Marker(place, self.unique(rng, self.affix_maker()), self.unique(rng, self.affix_maker()))
        else:
            marker = Marker(place, self.unique(rng, self.affix_maker(place == 'infix')))
        self.markers[name] = marker

    def vowel_pattern(self, rng):
        return [(rng.choice(self.vowels), '') for _ in range(rng.choice((1, 2)))]

    def make_markers(self):
        if self.plural != 'none':
            by_class = self.classes > 1 and self.plural in ('prefix', 'suffix') and pick(self.seed, 'plural by class').random() < 0.6
            self.plural_by_class = by_class
            for c in range(self.classes if by_class else 1):
                self.add(f'plural:{c + 1}' if by_class else 'plural', self.plural)
        if self.dual:
            self.add('dual', self.plural if self.plural in ('prefix', 'suffix', 'before', 'after') else 'suffix')
        if self.few:
            self.add('few', self.plural if self.plural in ('prefix', 'suffix', 'before', 'after') else 'suffix')
        if self.definite != 'none':
            self.add('definite', self.definite)
        for name in ('this', 'that'):
            self.add(name, self.demonstrative)
        if self.class_prefix:
            for c in range(self.classes):
                self.add(f'class:{c + 1}', 'prefix')
        if self.concord:
            for c in range(self.classes):
                self.add(f'agreeing:{c + 1}', 'prefix' if self.class_prefix else 'suffix')
        if self.classifiers:
            for kind in ('people', 'animals', 'things'):
                self.add(f'counting {kind}', 'word')
        for name in {'accusative': ['object'], 'ergative': ['agent'], 'tripartite': ['agent', 'object'], 'marked nominative': ['subject'],
                     'active': ['agent'], 'split': ['agent', 'object'], 'none': []}[self.case]:
            self.add(name, self.case_place)
        for role in ROLES:
            self.add(role, self.case_place if self.oblique_case else self.adposition)
        if self.possession in ('owner suffix', 'owner prefix', 'head suffix', 'head prefix'):
            self.add('possession', self.possession.split()[1])
        elif self.possession == 'word':
            self.add('possession', 'word')
        if self.own != 'none':
            for name in self.pronouns:
                self.add(f'own:{name}', self.own)
        for name in self.tenses[1:]:
            self.add(name, self.future if name == 'future' else self.past)
        if self.ongoing:
            self.add('ongoing', pick(self.seed, 'ongoing').choice(('suffix', 'prefix', 'before', 'after', 'full copy')))
        self.add('negation', self.negation)
        if self.evidential:
            for name in ('they say', 'it seems'):
                self.add(name, self.evidential_place)
        for role, place in (('subject', self.subject_index), ('object', self.object_index)):
            if place == 'none':
                continue
            if self.index_kind == 'number':
                names = ['plural']
            elif self.index_kind == 'class':
                names = [f'class {c + 1}' for c in range(self.classes)]
            else:
                names = [*self.pronouns, 'one', 'many']
                if pick(self.seed, 'zero third', role).random() < 0.5:
                    names.remove('one')
                if self.plural == 'none':
                    names = [n for n in names if n != 'many']
            for name in names:
                self.add(f'{role}:{name}', place)
        if self.question in ('start', 'end', 'second'):
            self.add('question', self.question)
        elif self.question == 'verb suffix':
            self.add('question', 'suffix')
        if self.relatives:
            self.add('relative', 'word')
        if self.command != 'none':
            self.add('command', self.command)
        for name in JOINING + SUBORDINATING:
            self.add(name, 'word')
        if self.number_link and self.base != 'few':
            self.add('number link', 'word')
        if self.writing.type == 'morphemes':  # give out the signs in a fixed order, whatever is written first
            for label in [*self.roots, *sorted(self.markers)]:
                self.writing.morpheme_sign(label)
        rng = pick(self.seed, 'slots')
        self.noun_slots = tuple(rng.sample(('number', 'case', 'definite', 'possession'), 4)) + ('own',)
        self.verb_slots = tuple(rng.sample(('tense', 'ongoing', 'negation', 'subject', 'object', 'source', 'question'), 7))

    def show(self, form):
        """A form as the grammar prints it: in the language's letters if they are Latin, in IPA otherwise."""
        if self.script != 'latin':
            return ipa(form)
        out = ''
        for sound, tone in form:
            letter = sound if sound in 'AI' else self.writing.signs[sound]
            out += unicodedata.normalize('NFC', letter + tone)
        return out


def plain_name(form):
    """A plain spelling of a language's name."""
    plain = {'ʃ': 'sh', 'ʒ': 'zh', 'ŋ': 'ng', 'ɲ': 'ny', 'θ': 'th', 'ð': 'dh', 'j': 'y', 'ɡ': 'g', 'ɢ': 'g', 'χ': 'kh', 'x': 'kh', 'ɣ': 'gh', 'ʔ': 'k', 'ʕ': 'h',
             'ħ': 'h', 'ɛ': 'e', 'ɔ': 'o', 'ə': 'e', 'ɨ': 'i', 'ɯ': 'u', 'ʊ': 'u', 'ɪ': 'i', 'æ': 'a', 'ɑ': 'a', 'ʌ': 'a', 'ø': 'o', 'œ': 'o', 'ɐ': 'a', 'ɤ': 'o',
             'ɓ': 'b', 'ɗ': 'd', 'ɖ': 'd', 'ʈ': 't', 'ɳ': 'n', 'ɭ': 'l', 'ɬ': 'l', 'ʎ': 'ly', 'ɾ': 'r', 'ɽ': 'r', 'ɹ': 'r', 'ɻ': 'r', 'ʀ': 'r', 'ʁ': 'r', 'β': 'v',
             'ɸ': 'f', 'ʂ': 'sh', 'ʐ': 'zh', 'ɕ': 'sh', 'ʑ': 'zh', 'ç': 'h', 'ʝ': 'y', 'ʋ': 'v', 'ɰ': 'w', 'ʉ': 'u', 'ɟ': 'j', 'c': 'ch'}
    out = ''
    for sound, _ in form:
        for c in unicodedata.normalize('NFD', sound):
            out += plain.get(c, c if c.isascii() and c.isalpha() else '')
    return out or 'Ana'


class Vocabulary:
    """The words one puzzle or one document uses, drawn from every topic, with something for each verb to act on."""

    def __init__(self, rng, size=1, pool=None):
        words = world()['words']
        allowed = None if pool is None else set(pool)
        by_kind = {}
        for noun, (_, kind) in words['nouns'].items():
            if allowed is None or noun in allowed:
                by_kind.setdefault(kind, []).append(noun)
        verbs = {v: w for v, w in words['verbs'].items() if allowed is None or v in allowed}
        adjectives = [a for a in words['adjectives'] if allowed is None or a in allowed]

        def nouns_for(need, count):
            kinds = [k for k in CATEGORIES[need] if k in by_kind]
            found = []
            for _ in range(count * 20):
                noun = rng.choice(by_kind[rng.choice(kinds)])
                if noun not in found and len(found) < count:
                    found.append(noun)
            return found
        objects = {}
        for verb, entry in verbs.items():
            if 'object' in entry['frames']:
                objects.setdefault(entry['frames']['object'], []).append(verb)
        kinds = rng.sample(sorted(objects), min(3, len(objects)))
        self.transitive = [v for kind in kinds for v in rng.sample(sorted(objects[kind]), min(size, len(objects[kind])))]
        alone = sorted(v for v in verbs if 'alone' in verbs[v]['frames'] and v not in self.transitive)
        self.intransitive = rng.sample(alone, min(2 * size, len(alone)))
        giving = sorted(v for v in verbs if 'give' in verbs[v]['frames'] and v not in self.transitive)
        self.giving = rng.sample(giving, min(max(1, size // 3), len(giving)))
        nouns = nouns_for('living', 3 + size) + nouns_for('concrete', size) + nouns_for('place', size) + nouns_for('tool', max(1, size // 2))
        for kind in sorted({verbs[v]['frames']['object'] for v in self.transitive} - {'any', 'living'}):  # sorted: a set's order changes from run to run
            nouns += nouns_for(kind, size)
        other = [n for kind in by_kind for n in by_kind[kind]]
        nouns += rng.sample(other, min(size, len(other)))
        self.nouns = list(dict.fromkeys(nouns))
        self.adjectives = rng.sample(adjectives, min(2 + size, len(adjectives)))
        self.units = rng.sample(range(2, 5), 2)
        self.larger = rng.random() < 0.5
        self.verbs = [*self.transitive, *self.intransitive, *self.giving]

    def lemmas(self):
        return [*self.nouns, *self.verbs, 'be', *self.adjectives]

    def of(self, need):
        kinds = world()['words']['nouns']
        if need == 'any':
            return self.nouns
        return [n for n in self.nouns if kinds[n][1] in CATEGORIES[need]]


def draw_grammar(rng, origin):
    knobs = {}
    for name, options in KNOBS.items():
        recorded = origin['grammar'].get(name) if origin else None
        if origin and name in ('definite_objects_only', 'class_prefix', 'number_link', 'few') and not recorded:
            recorded = [False]
        if origin and name == 'index_kind':
            recorded = ['person']  # what the databases record under agreement
        knobs[name] = rng.choice(recorded or options)
    return knobs


def draw_sounds(rng, origin, wide):
    """Sounds for a language: some of a real inventory, always with enough to make words from."""
    consonants, vowels = origin['consonants'], origin['vowels']
    most = (20, 8) if wide else (14, 6)
    if len(consonants) > most[0]:
        kept = set(rng.sample(consonants, most[0]))
        consonants = [c for c in consonants if c in kept]
    if len(vowels) > most[1]:
        plain = [v for v in vowels if len(v) == 1]
        kept = set(rng.sample(plain, min(len(plain), most[1] - 2)))
        kept.update(rng.sample([v for v in vowels if v not in kept], most[1] - len(kept)))
        vowels = [v for v in vowels if v in kept]
    count = min(origin['tones'], 5)
    tones = list(TONES.values())[:count] if count > 1 else []
    return consonants, vowels, tones


@lru_cache(maxsize=None)
def script_groups():
    groups = {}
    for name, system in world()['scripts'].items():
        kind = 'logographic' if system['type'] in ('morphemes', 'maya') or 'classes' in system or 'logograms' in system else system['type']
        groups.setdefault('latin' if name == 'latin' else kind, []).append(name)
    return groups


def draw_script(rng, origin, consonants, vowels):
    if origin and origin['script'] and rng.random() < 0.75 and fits(origin['script'], consonants, vowels):
        return origin['script']
    groups = script_groups()
    weights = {'latin': 20, 'alphabet': 20, 'abjad': 12, 'abugida': 18, 'syllabary': 16, 'logographic': 12, 'hangul': 2}
    while True:
        name = rng.choice(groups[rng.choices(list(weights), list(weights.values()))[0]])
        if fits(name, consonants, vowels):
            return name


def random_language(seed, world_kind='mixed', script=None, size=1, language=None, change=None):
    """A language from a seed. `change` replaces some knobs and leaves every other rule and word as it was."""
    rng = random.Random(seed)
    languages = world()['languages']
    if world_kind == 'mixed':
        world_kind = rng.choice(('real', 'wild'))
    if language:
        origin = next((l for l in languages if language.lower() in (l['name'].lower(), l['id'])), None)
        if origin is None:
            raise SystemExit(f'No language called {language} in the data.')
    else:
        historical = [l for l in languages if l['historical']]
        origin = rng.choice(historical) if world_kind == 'real' and rng.random() < 0.2 else rng.choice(languages)
    consonants, vowels, tones = draw_sounds(rng, origin, size > 1)
    if world_kind == 'wild' and not language:
        source = None
    else:
        source = origin
    knobs = draw_grammar(rng, source)
    drawn = draw_script(rng, source, consonants, vowels)
    script = script or drawn
    if not fits(script, consonants, vowels):
        raise Exhausted
    pool = None
    if world()['scripts'][script].get('logograms') == 'han':
        pool = world()['words']['han']
    vocabulary = Vocabulary(rng, size, pool)
    return Language(seed, {**knobs, **(change or {})}, consonants, vowels, tones, script, vocabulary, source)


# word building

def harmonize(language, form, stem):
    if not language.harmony:
        return list(form)
    last = next((s for s, _ in reversed(stem) if s in language.vowels), language.vowels[0])
    side = 1 if has(last, FRONT) else 0
    return [(language.harmony[s][side], t) if s in language.harmony else (s, t) for s, t in form]


def boundary(language, left, right):
    vowels = language.vowels
    if left in vowels and right in vowels:
        return 'VV'
    if left in language.voiced and right in vowels:
        return 'stop V'
    if left not in vowels and right not in vowels:
        return 'CC'
    return None


def settle_nasal(language, left, right, atoms):
    """n before a labial consonant becomes m, if the language does that."""
    if language.nasals and left and right and left[-1][0] == 'n' and right[0][0] in language.nasals:
        left[-1] = ('m', '')
        atoms.add(('nasal',))
        return True
    return False


def suffix(language, word, label, form, atoms, kind='affix'):
    form = list(form)
    last = word.morphs[-1][1]
    context = boundary(language, last[-1][0], form[0][0]) if last else None
    if context:
        rule = language.rules[context]
        atoms.add(('boundary', context, rule))
        root = word.morphs[-1][2] == 'root'
        if rule == 'delete' and len(last) > 1:
            last.pop()
            word.changed |= root
        elif rule == 'glide':
            form.insert(0, (language.glide, ''))
        elif rule == 'voice':
            last[-1] = (language.voiced[last[-1][0]], '')
            word.changed |= root
        elif rule == 'insert':
            form.insert(0, (language.epenthetic, language.tones[0] if language.tones else ''))
    if settle_nasal(language, last, form, atoms):
        word.changed |= word.morphs[-1][2] == 'root'
    word.morphs.append([label, form, kind])


def prefix(language, word, label, form, atoms, kind='affix'):
    form = list(form)
    first = word.morphs[0][1]
    context = boundary(language, form[-1][0], first[0][0]) if first and form else None
    if context and language.rules[context]:
        atoms.add(('prefix boundary', context))  # a solver must have seen that the suffix rules stop here
    settle_nasal(language, form, first, atoms)
    word.morphs.insert(0, [label, form, kind])


def first_syllable(language, segments):
    for i, (sound, _) in enumerate(segments):
        if sound in language.vowels:
            return segments[:i + 1]
    return segments


def change_root(language, word, marker, atoms, name):
    """Markers that reach inside the root."""
    root = next(m for m in word.morphs if m[2] == 'root' and m[0] == (word.lemma or m[0]))
    sounds = root[1]
    places = [i for i, (s, _) in enumerate(sounds) if s in language.vowels]
    if marker.place == 'vowel change':
        for n, i in enumerate(places):
            sounds[i] = (marker.form[min(n, len(marker.form) - 1)][0], sounds[i][1])
    elif marker.place == 'tone change':
        for i in places[-1:]:
            sounds[i] = (sounds[i][0], marker.form[0])
    elif marker.place == 'infix':
        at = places[0]  # right before the first vowel
        form = harmonize(language, marker.form, sounds)
        where = word.morphs.index(root)
        word.morphs[where:where + 1] = [m for m in ([root[0], sounds[:at], 'root'], [name, form, 'affix'], [root[0], sounds[at:], 'root']) if m[1]]
        atoms.add((name, ipa(form)))
        word.changed = True
        return
    word.changed = True
    word.morphs.insert(word.morphs.index(root) + 1, [name, [], 'affix'])  # silent; a script that writes morphemes still shows it
    atoms.add((name, marker.place, str(marker.form)))


def inflect(language, word, features, slots, atoms, class_name=None):
    """Attach markers, from the root outward; return (words before, the word, words after)."""
    before, after, done = [], [], {'prefix': [], 'suffix': [], 'before': [], 'after': []}
    chosen = [(slot, features[slot]) for slot in slots if features.get(slot)]
    for places in (('vowel change', 'tone change'), ('infix',)):  # an infix splits the root, so it comes last
        for slot, name in chosen:
            if language.markers[name].place in places:
                change_root(language, word, language.markers[name], atoms, name)
    stem = word.segments()
    if class_name:
        form = harmonize(language, language.markers[class_name].form, stem)
        prefix(language, word, class_name, form, atoms)
        atoms.add((class_name, ipa(form)))
    for slot, name in chosen:
        marker = language.markers[name]
        place = marker.place
        if place in ('vowel change', 'tone change', 'infix', 'start', 'end', 'second'):
            continue
        if place == 'full copy':
            prefix(language, word, name, word.segments(), atoms, 'copy')
            atoms.add((name, 'full copy'))
            sides = ['prefix']
        elif place == 'first syllable copied':
            prefix(language, word, name, first_syllable(language, word.segments()), atoms, 'copy')
            atoms.add((name, 'copy'))
            sides = ['prefix']
        elif place == 'before':
            before.insert(0, marker_word(language, name, atoms))
            sides = ['before']
        elif place == 'after':
            after.append(marker_word(language, name, atoms))
            sides = ['after']
        else:
            sides = ['prefix', 'suffix'] if place == 'both sides' else [place]
            for side in sides:
                form = harmonize(language, marker.other if place == 'both sides' and side == 'suffix' else marker.form, stem)
                atoms.add((name, side, ipa(form)))
                (prefix if side == 'prefix' else suffix)(language, word, name, form, atoms)
        for side in sides:
            atoms.update(('stack', inner, slot) for inner in done[side])
            done[side].append(slot)
    return before, word, after


def marker_word(language, name, atoms):
    atoms.add((name, ipa(language.markers[name].form)))
    return Word(None, None, name, language.markers[name].form)


def root_word(language, lemma, category, atoms):
    atoms.add(('root', lemma))
    return Word(lemma, category, lemma, language.roots[lemma])


# phrases and clauses

def adjective_word(language, adjective, noun, atoms):
    word = root_word(language, adjective, 'adjective', atoms)
    if language.concord:
        name = f'agreeing:{language.class_of[noun] + 1}'
        marker = language.markers[name]
        form = harmonize(language, marker.form, word.segments())
        atoms.update({(name, ipa(form)), ('class', noun)})
        (prefix if marker.place == 'prefix' else suffix)(language, word, name, form, atoms)
    return word


def count_words(language, number, atoms):
    """A number in the language: units, tens and how they combine."""
    if language.base == 'few' or number in language.number_words():
        return [root_word(language, f'#{number}', 'number', atoms)]
    base = language.base
    times, rest = divmod(number, base)
    if times == 0:  # eleven to nineteen in a base-twenty system
        big, small = [root_word(language, '#10', 'number', atoms)], count_words(language, number - 10, atoms)
    else:
        big = ([] if times == 1 else count_words(language, times, atoms)) + [root_word(language, f'#{base}', 'number', atoms)]
        small = count_words(language, rest, atoms) if rest else []
        atoms.add(('multiple', times > 1))
    if small:
        atoms.add(('number order', language.big_first))
        link = [marker_word(language, 'number link', atoms)] if 'number link' in language.markers else []
        return big + link + small if language.big_first else small + link + big
    return big


def noun_phrase(language, phrase, case, atoms, owner=False):
    """The words of a phrase. `case` is a marker's name or None; `owner` marks a possessor."""
    if language.memo is None:
        return build_noun_phrase(language, phrase, case, atoms, owner)
    key = phrase, case, owner
    if key not in language.memo:
        language.memo[key] = build_noun_phrase(language, phrase, case, atoms, owner)
    return language.memo[key]


def build_noun_phrase(language, phrase, case, atoms, owner):
    place = language.possession.split()
    features = {'case': case}
    if owner and place[0] == 'owner':
        features['possession'] = 'possession'
    if is_pronoun(phrase):
        before, word, after = inflect(language, root_word(language, phrase.noun, None, atoms), features, language.noun_slots, atoms)
        return [*before, word, *after]
    noun = phrase.noun
    noun_class = language.class_of[noun]
    kind = world()['words']['nouns'][noun][1]
    word = root_word(language, noun, kind, atoms)
    counted = phrase.count
    if phrase.det == 'the' and language.definite != 'none':
        features['definite'] = 'definite'
    if phrase.few and language.few:
        features['number'] = 'few'
    elif counted == 2 and language.dual:
        features['number'], counted = 'dual', None
    elif phrase.plural and language.plural != 'none':
        irregular = language.irregular.get((noun, 'plural'))
        if irregular:
            word = Word(noun, kind, noun, irregular)
            word.changed = True
            atoms.add(('irregular', noun))
        else:
            features['number'] = f'plural:{noun_class + 1}' if language.plural_by_class else 'plural'
            if language.plural_by_class:
                atoms.add(('class', noun))
        word.plural = True
    own = phrase.possessor and is_pronoun(phrase.possessor) and language.own != 'none'
    if own:
        features['own'] = f'own:{phrase.possessor.noun}'
    elif phrase.possessor and place[0] == 'head':
        features['possession'] = 'possession'
    class_name = f'class:{noun_class + 1}' if language.class_prefix else None
    if class_name:
        atoms.add(('class', noun))
    before, word, after = inflect(language, word, features, language.noun_slots, atoms, class_name)
    core = [word]

    def put(words, side):
        return [*words, *core] if side == 'before' else [*core, *words]
    extras = 0
    if phrase.adjective:
        core = put([adjective_word(language, phrase.adjective, noun, atoms)], language.adjective)
        atoms.add(('adjective', language.adjective))
        extras += 1
    if counted:
        words = count_words(language, counted, atoms)
        if language.classifiers:
            name = 'counting people' if kind == 'person' else 'counting animals' if kind in LIVING else 'counting things'
            words.append(marker_word(language, name, atoms))
        core = put(words, language.numeral)
        atoms.add(('numeral', language.numeral))
        extras += 1
    if phrase.det in ('this', 'that'):
        core = put([marker_word(language, phrase.det, atoms)], language.demonstrative)
        extras += 1
    if phrase.possessor and not own:
        words = noun_phrase(language, phrase.possessor, None, atoms, owner=True)
        if language.possession == 'word':
            link = marker_word(language, 'possession', atoms)
            words = [*words, link] if language.possessor == 'before' else [link, *words]
        core = put(words, language.possessor)
        atoms.add(('possessor', language.possessor, language.possession))
        extras += 1
    if extras > 1:
        atoms.add(('two modifiers',))
    if extras and (before or after):
        atoms.add(('marker words outside',))
    words = [*before, *core, *after]
    if phrase.relative:
        clause = relative_clause(language, phrase, atoms)
        words = [*clause, *words] if language.relative == 'before' else [*words, *clause]
    return words


def index_name(language, role, phrase):
    """Which ending a verb takes for a participant, or None."""
    if language.index_kind == 'number':
        name = 'plural' if phrase.plural and language.plural != 'none' or phrase.noun in ('we', 'you and I', 'they and I') else None
    elif language.index_kind == 'class':
        name = None if is_pronoun(phrase) else f'class {language.class_of[phrase.noun] + 1}'
    elif is_pronoun(phrase):
        name = phrase.noun
    else:
        name = 'many' if phrase.plural else 'one'
    return f'{role}:{name}' if f'{role}:{name}' in language.markers else None


def verb_words(language, verb, tense, subject, object_, atoms, negated=False, ongoing=False, source='', question=False, incorporated=None):
    features = {'tense': tense if tense in language.markers else None, 'ongoing': 'ongoing' if ongoing else None,
                'negation': 'negation' if negated else None, 'source': source or None,
                'question': 'question' if question and language.question == 'verb suffix' else None}
    object_ = object_ if isinstance(object_, Phrase) and verb != 'be' else None
    command = tense == 'command'
    if language.subject_index != 'none' and (language.index_alignment == 'accusative' or object_) and not command:
        features['subject'] = index_name(language, 'subject', subject)
        atoms.add(('subject index', language.index_kind, features['subject']))
    target = (None if command else subject) if language.index_alignment == 'ergative' and not object_ else object_
    if language.object_index != 'none' and target:
        features['object'] = index_name(language, 'object', target)
        atoms.add(('object index', language.index_kind, features['object']))
    if language.index_kind == 'class':
        atoms.update(('class', p.noun) for p in (subject, object_) if p and not is_pronoun(p))
    if language.memo is None:
        return build_verb(language, verb, tense, features, atoms, incorporated)
    key = verb, tense, tuple(features.items()), incorporated
    if key not in language.memo:
        language.memo[key] = build_verb(language, verb, tense, features, atoms, incorporated)
    return language.memo[key]


def build_verb(language, verb, tense, features, atoms, incorporated):
    word = root_word(language, verb, 'verb', atoms)
    irregular = language.irregular.get((verb, 'past')) if tense == 'past' else None
    if irregular:
        word = Word(verb, 'verb', verb, irregular)
        word.changed, features['tense'] = True, None
        atoms.add(('irregular', verb))
    if incorporated:
        word.morphs.insert(0, [incorporated, list(language.roots[incorporated]), 'root'])
        atoms.update({('root', incorporated), ('incorporation',)})
    before, word, after = inflect(language, word, features, language.verb_slots, atoms)
    return [*before, word, *after]


def case_for(language, role, verb, transitive, tense, phrase):
    """The case marker for a subject or object, or None."""
    case = language.case
    if case == 'split':
        case = 'ergative' if tense in ('past', 'yesterday', 'long ago') else 'accusative'
    if role == 'object':
        if case not in ('accusative', 'tripartite'):
            return None
        if language.definite_objects_only and phrase.det == 'a':
            return None
        return 'object'
    if case == 'marked nominative':
        return 'subject'
    if transitive:
        return 'agent' if case in ('ergative', 'tripartite', 'active') else None
    if case == 'active' and verb != 'be' and world()['words']['verbs'][verb]['frames'].get('alone') == 'act':
        return 'agent'
    return None


def relative_clause(language, head, atoms):
    relative = head.relative
    bare = replace(head, relative=None)
    subject, object_ = (bare, relative.other) if relative.head_role == 'subject' else (relative.other, bare)
    role = 'object' if relative.head_role == 'subject' else 'subject'
    case = case_for(language, role, relative.verb, True, relative.tense, relative.other)
    parts = {'O' if role == 'object' else 'S': noun_phrase(language, relative.other, case, atoms),
             'V': verb_words(language, relative.verb, relative.tense, subject, object_, atoms)}
    words = [w for part in language.order if part in parts for w in parts[part]]
    atoms.update({('relative', relative.head_role), ('relative side', language.relative, language.relativizer)})
    marker = marker_word(language, 'relative', atoms)
    return [marker, *words] if language.relativizer == 'before' else [*words, marker]


def can_incorporate(language, clause):
    object_ = clause.object
    return (language.incorporation and isinstance(object_, Phrase) and clause.verb != 'be' and not is_pronoun(object_)
            and object_.det == 'a' and not object_.plural and simple(object_))


def realize(language, clause, order=None):
    """The words of a clause, and the facts a solver must have seen to produce it."""
    if clause.then:
        link, second = clause.then
        mine, its = order.split('/') if order else (None, None)
        first, atoms = realize(language, replace(clause, then=None), mine)
        other, more = realize(language, second, its)
        atoms = atoms | more
        word = marker_word(language, link, atoms)
        if link in JOINING:
            return [*first, word, *other], atoms
        other = [word, *other] if language.subordinator == 'before' else [*other, word]
        atoms.update({('subordinator', language.subordinator), ('subordinate first', language.subordinate_first)})
        return [*other, *first] if language.subordinate_first else [*first, *other], atoms
    atoms = set()
    incorporated = clause.object.noun if can_incorporate(language, clause) else None
    copular = clause.verb == 'be'
    object_ = None if incorporated else clause.object
    transitive = object_ is not None and not copular
    parts = {}
    dropped = is_pronoun(clause.subject) and language.drop and language.shows_person and not copular \
        and not (language.index_alignment == 'ergative' and not transitive and 'object:I' not in language.markers)
    if clause.tense == 'command':
        atoms.add(('command', language.command))
    elif dropped:
        atoms.add(('pronoun left out',))
    else:
        case = case_for(language, 'subject', clause.verb, transitive, clause.tense, clause.subject)
        atoms.add(('subject case', language.case, case, transitive))
        parts['S'] = noun_phrase(language, clause.subject, case, atoms)
    if isinstance(object_, str):
        parts['O'] = [adjective_word(language, object_, clause.subject.noun, atoms)] if not is_pronoun(clause.subject) else [
            root_word(language, object_, 'adjective', atoms)]
    elif object_:
        case = None if copular else case_for(language, 'object', clause.verb, True, clause.tense, object_)
        atoms.add(('object case', language.case, case))
        parts['O'] = noun_phrase(language, object_, case, atoms)
    silent = copular and language.copula == 'zero' and clause.tense == 'present' and not (clause.negated or clause.question or clause.source)
    if silent:
        atoms.add(('no word for be',))
    else:
        parts['V'] = verb_words(language, clause.verb, clause.tense, clause.subject, object_, atoms, clause.negated, clause.ongoing, clause.source,
                                clause.question, incorporated)
    if language.free_order:
        order = order or language.order
        atoms.add(('order', 'free'))
    else:
        order = language.order
        atoms.add(('order', ''.join(p for p in order if p in parts)))
    if clause.question and language.question == 'verb first':
        order = 'V' + order.replace('V', '')
        atoms.add(('question', 'verb first'))
    pieces = [parts[p] for p in order if p in parts]
    if clause.oblique:
        role, phrase = clause.oblique
        extra = noun_phrase(language, phrase, role, atoms)
        names = [p for p in order if p in parts]
        place = {'start': 0, 'end': len(pieces)}.get(language.oblique)
        if place is None:
            verb = names.index('V') if 'V' in names else len(names)
            place = verb if language.oblique == 'before verb' else min(verb + 1, len(pieces))
        pieces.insert(place, extra)
        atoms.add(('oblique', language.oblique))
    for name, needed in (('negation', clause.negated), (clause.source, clause.source), ('question', clause.question)):
        marker = language.markers.get(name) if needed else None
        if marker and marker.place in ('start', 'end', 'second'):
            at = {'start': 0, 'end': len(pieces), 'second': 1}[marker.place]
            pieces.insert(at, [marker_word(language, name, atoms)])
            atoms.add(('clause marker', name, marker.place))
    return [w for piece in pieces for w in piece], atoms


def orders(language, clause):
    if not language.free_order:
        return [None]
    each = [''.join(p) for p in permutations('SOV')]
    return [f'{a}/{b}' for a in each for b in each] if clause.then else each


def write(language, words, used=None, question=False):
    """A sentence in the language's script. Only a language whose questions look like statements writes a question mark."""
    return language.writing.join(words, used) + question_mark(language, question)


def question_mark(language, question):
    return '?' if question and language.question == 'none' else ''


def speak(language, words):
    return ' '.join(ipa(w.segments()) for w in words)


def sentence(language, clause, order=None, used=None):
    return write(language, realize(language, clause, order)[0], used, clause.question)


def gloss(words):
    """The sentence morpheme by morpheme, as linguists write it: king-plural see-past."""
    return ' '.join('-'.join(plain_label(m[0]).replace(' ', '.') for m in w.morphs) for w in words)


# English

def english_number(number):
    return UNITS[number] if number < 20 else TENS[number // 10] + (f'-{UNITS[number % 10]}' if number % 10 else '')


def article(word):
    return 'an' if word == 'honest' or word[0] in 'aeiou' and not word.startswith('uni') else 'a'


def english_phrase(phrase, object_=False, possessive=False):
    if is_pronoun(phrase):
        return [PRONOUNS[phrase.noun][2 if possessive else 1 if object_ else 0]]
    plural, _ = world()['words']['nouns'][phrase.noun]
    core = ([english_number(phrase.count)] if phrase.count else []) + ([phrase.adjective] if phrase.adjective else []) + [plural if phrase.plural else phrase.noun]
    if phrase.possessor:
        words = [*english_phrase(phrase.possessor, possessive=True), *core]
    elif phrase.few:
        words = ['a few', *core]
    elif phrase.det == 'the':
        words = ['the', *core]
    elif phrase.det in ('this', 'that'):
        words = [{'this': 'these', 'that': 'those'}[phrase.det] if phrase.plural else phrase.det, *core]
    elif phrase.plural:
        words = core
    else:
        words = [article(core[0]), *core]
    if possessive:
        words[-1] += "'" if phrase.plural and words[-1].endswith('s') else "'s"
    if phrase.relative:
        relative = phrase.relative
        if relative.head_role == 'subject':
            words += ['that', english_verb(relative.verb, relative.tense, phrase), *english_phrase(relative.other, object_=True)]
        else:
            words += ['that', *english_phrase(relative.other), english_verb(relative.verb, relative.tense, relative.other)]
    return words


def english_verb(verb, tense, subject):
    third, past, _ = world()['words']['verbs'][verb]['forms']
    if tense != 'present':
        return past
    return verb if subject.plural or is_pronoun(subject) else third


def english(clause):
    text = english_clause(clause)
    if clause.then:
        text += f' {clause.then[0]} {english_clause(clause.then[1])}'
    return text[0].upper() + text[1:] + ('?' if clause.question else '.')


def english_clause(clause):
    subject = clause.subject
    singular = not subject.plural and not is_pronoun(subject)
    many = subject.plural or subject.noun in ('we', 'you', 'you and I', 'they and I')
    past = clause.tense in ('past', 'yesterday', 'long ago')
    words = english_phrase(subject)
    rest = []
    if isinstance(clause.object, str):
        rest = [clause.object]
    elif clause.object:
        rest = english_phrase(clause.object, object_=True)
    if clause.oblique:
        rest += [clause.oblique[0], *english_phrase(clause.oblique[1], object_=True)]
    if clause.tense in ('yesterday', 'long ago'):
        rest.append(clause.tense)
    be = ('were' if many else 'was') if past else ('am' if subject.noun == 'I' else 'are' if many else 'is')
    no = ['not'] if clause.negated else []
    if clause.tense == 'command':
        return ' '.join([*(['do', 'not'] if clause.negated else []), clause.verb, *rest])
    main = {'be': 'being'}.get(clause.verb) or world()['words']['verbs'].get(clause.verb, {'forms': [0, 0, 0]})['forms'][2]
    if clause.verb == 'be' or clause.ongoing:
        tail = [] if clause.verb == 'be' else [main]
        helper, tail = ('will', ['be', *tail]) if clause.tense == 'future' else (be, tail)
        words = [helper, *words, *tail] if clause.question else [*words, helper, *no, *tail]
    elif clause.question or clause.negated or clause.tense == 'future':
        helper = 'will' if clause.tense == 'future' else 'did' if past else 'does' if singular else 'do'
        words = [helper, *words, clause.verb] if clause.question else [*words, helper, *no, clause.verb]
    else:
        words.append(english_verb(clause.verb, clause.tense, subject))
    return {'they say': 'they say that ', 'it seems': 'it seems that '}.get(clause.source, '') + ' '.join(words + rest)


# drawing meanings

def random_phrase(rng, language, nouns, depth=0, plain=False, avoid=()):
    """A phrase whose meaning the language can show."""
    options = [n for n in nouns if n not in avoid] or nouns
    noun = rng.choice(options)
    det = rng.choice(('the', 'the', 'a', 'a', 'this', 'that')) if language.definite != 'none' else rng.choice(('the', 'the', 'the', 'this', 'that'))
    if plain:
        det = rng.choice(('the', 'a')) if language.definite != 'none' else 'the'
        return Phrase(noun, language.plural != 'none' and rng.random() < 0.35, det)
    count, few = None, False
    if rng.random() < 0.15:
        count = random_count(rng, language)
    elif language.few and rng.random() < 0.15:
        few, det = True, 'a'
    plural = bool(count) or few or language.plural != 'none' and rng.random() < 0.3
    adjective = rng.choice(language.vocabulary.adjectives) if rng.random() < 0.3 else None
    possessor = relative = None
    roll = rng.random()
    living = [n for n in language.vocabulary.of('living') if n != noun]
    if roll < 0.15 and not few:
        possessor = Phrase(rng.choice(language.pronouns[:3]), det='') if rng.random() < 0.35 else random_phrase(rng, language, living, plain=True)
        det = ''
    elif depth and language.relatives and roll < 0.27 and language.vocabulary.transitive:
        verb = rng.choice(language.vocabulary.transitive)
        needs = world()['words']['verbs'][verb]['frames']['object']
        kind = world()['words']['nouns'][noun][1]
        tenses = [t for t in language.tenses if t in ('present', 'past')]
        role = 'subject'
        if (needs == 'any' or kind in CATEGORIES.get(needs, ())) and rng.random() < 0.5:
            role = 'object'
        others = living if role == 'object' else [n for n in language.vocabulary.of(needs) if n != noun]
        if others and (role == 'object' or kind in LIVING):
            relative = Relative(verb, random_phrase(rng, language, others, plain=True), role, rng.choice(tenses))
    if language.definite == 'none' and det == 'a' and not few:
        det = 'the'
    return Phrase(noun, plural, det, adjective, count, few, possessor, relative)


def random_count(rng, language):
    units = language.vocabulary.units
    unit = rng.choice(units)
    if language.base == 'few' or not language.vocabulary.larger or rng.random() < 0.5:
        return unit
    base = language.base
    if base == 20 and rng.random() < 0.3:
        return 10 + unit
    times = rng.choice((1, rng.choice(units)))
    return times * base + rng.choice((0, unit))


def random_clause(rng, language):
    """A sentence to say: most are one clause, some are two, and some are commands."""
    clause, roll = random_simple_clause(rng, language), rng.random()
    if roll < 0.1:
        return as_command(clause)
    if roll < 0.25:
        return joined(clause, rng.choice(JOINING + SUBORDINATING), random_simple_clause(rng, language))
    return clause


def as_command(clause):
    """"Take the cup." from "The king took the cup.", or the clause itself if nobody could be told to do it."""
    if clause.verb == 'be':
        return clause
    return replace(clause, subject=Phrase('you', det=''), tense='command', question=False, ongoing=False, source='')


def joined(first, link, second):
    """Two clauses with a linking word. Neither asks or reports, and "when" and "if" keep to one tense, which is not the future."""
    first, second = replace(first, question=False, source='', then=None), replace(second, question=False, source='', then=None)
    if link in ('when', 'if'):
        tense = first.tense if first.tense not in ('future', 'command') else 'present'
        first, second = replace(first, tense=tense), replace(second, tense=tense)
    return replace(first, then=(link, second))


def random_simple_clause(rng, language):
    vocabulary, words = language.vocabulary, world()['words']['verbs']
    living = vocabulary.of('living')
    tense = rng.choice(language.tenses)
    question = rng.random() < 0.15
    negated = not question and rng.random() < 0.22
    source = rng.choice(('they say', 'it seems')) if language.evidential and not question and rng.random() < 0.2 else ''
    ongoing = language.ongoing and rng.random() < 0.25
    roll = rng.random()
    subject = Phrase(rng.choice(language.pronouns), det='') if rng.random() < 0.2 else random_phrase(rng, language, living, depth=1)
    oblique = None
    if roll < 0.14:  # the king is old, the king is a farmer
        people = [n for n in living if world()['words']['nouns'][n][1] == 'person' and n != subject.noun]
        if rng.random() < 0.7 or not people or is_pronoun(subject) or language.definite == 'none' or subject.plural:
            thing = subject if is_pronoun(subject) else replace(random_phrase(rng, language, vocabulary.nouns), relative=None)
            return Clause(thing, 'be', rng.choice([a for a in vocabulary.adjectives if a != thing.adjective]), tense, negated, question, False, source)
        return Clause(subject, 'be', Phrase(rng.choice(people)), tense, negated, question, False, source)
    if roll < 0.24 and vocabulary.giving:
        thing = random_phrase(rng, language, vocabulary.of('concrete'))
        oblique = ('to', random_phrase(rng, language, living, plain=True, avoid=(subject.noun,)))
        return Clause(subject, rng.choice(vocabulary.giving), thing, tense, negated, question, ongoing, source, oblique)
    if rng.random() < 0.22:
        role = rng.choice(('in', 'from', 'with', 'for'))
        nouns = vocabulary.of(ROLES[role])
        if nouns:
            oblique = (role, random_phrase(rng, language, nouns, plain=True, avoid=(subject.noun,)))
    if roll < 0.7 and vocabulary.transitive:
        verb = rng.choice(vocabulary.transitive)
        nouns = vocabulary.of(words[verb]['frames']['object'])
        avoid = (subject.noun, oblique[1].noun if oblique else '')
        object_ = random_phrase(rng, language, nouns, avoid=avoid)
        if words[verb]['things_too'] and rng.random() < 0.3:
            subject = replace(random_phrase(rng, language, [n for n in vocabulary.nouns if n not in living] or living, avoid=(object_.noun,)), relative=None)
        return Clause(subject, verb, object_, tense, negated, question, ongoing, source, oblique)
    verb = rng.choice(vocabulary.intransitive)
    if words[verb]['things_too'] and rng.random() < 0.6:
        subject = replace(random_phrase(rng, language, vocabulary.nouns), relative=None)
    return Clause(subject, verb, None, tense, negated, question, ongoing, source, oblique)


def shown_order(rng, language, clause):
    if not language.free_order:
        return None
    return '/'.join(''.join(rng.sample('SOV', 3)) for _ in range(2 if clause.then else 1))


# is an English answer the only one?

def phrase_variants(language, phrase, nouns):
    """Every phrase one change away that the language could mean."""
    if is_pronoun(phrase):
        return [replace(phrase, noun=p) for p in language.pronouns if p != phrase.noun] + [Phrase(n, det='the') for n in nouns]
    vocabulary = language.vocabulary
    dets = ('a', 'the', 'this', 'that') if language.definite != 'none' else ('the', 'this', 'that')
    out = [replace(phrase, noun=n) for n in nouns if n != phrase.noun]
    if not phrase.count and not phrase.few and language.plural != 'none':
        out.append(replace(phrase, plural=not phrase.plural))
    if not phrase.possessor and not phrase.few:
        out += [replace(phrase, det=d) for d in dets if d != phrase.det]
    out += [replace(phrase, adjective=a) for a in (None, *vocabulary.adjectives) if a != phrase.adjective]
    if not phrase.few:
        out += [replace(phrase, count=c, plural=True) for c in vocabulary.units if c != phrase.count]
    if phrase.count and language.plural != 'none':
        out.append(replace(phrase, count=None))
    if phrase.possessor:
        out.append(replace(phrase, possessor=None, det='the'))
        out += [replace(phrase, possessor=p) for p in phrase_variants(language, phrase.possessor, vocabulary.of('living')) if simple(p) and p.det not in ('this', 'that')]
    if phrase.relative:
        relative = phrase.relative
        out.append(replace(phrase, relative=None))
        out.append(replace(phrase, relative=replace(relative, head_role='object' if relative.head_role == 'subject' else 'subject')))
        out += [replace(phrase, relative=replace(relative, tense=t)) for t in language.tenses if t in ('present', 'past') and t != relative.tense]
        out += [replace(phrase, relative=replace(relative, verb=v)) for v in vocabulary.transitive if v != relative.verb]
        out += [replace(phrase, relative=replace(relative, other=p)) for p in phrase_variants(language, relative.other, vocabulary.nouns)
                if simple(p) and p.det not in ('this', 'that')]
    return out


def clause_variants(language, clause):
    """Every sentence one change away that the language could mean."""
    if clause.then:
        link, second = clause.then
        first = replace(clause, then=None)
        out = [replace(v, then=(link, second)) for v in clause_variants(language, first) if not (v.question or v.source)]
        out += [replace(clause, then=(link, v)) for v in clause_variants(language, second) if not (v.question or v.source)]
        return out + [replace(clause, then=(other, second)) for other in JOINING + SUBORDINATING if other != link] + [replace(second, then=(link, first))]
    vocabulary = language.vocabulary
    if clause.verb == 'be':
        verbs = []
    elif clause.verb in vocabulary.giving:
        verbs = vocabulary.giving
    else:
        verbs = vocabulary.transitive if clause.object else vocabulary.intransitive
    out = [replace(clause, verb=v) for v in verbs if v != clause.verb]
    out += [replace(clause, tense=t) for t in language.tenses if t != clause.tense]
    command = clause.tense == 'command'
    if command:
        out.append(replace(clause, negated=not clause.negated))
    elif clause.subject.noun == 'you':
        out.append(as_command(clause))
    if not clause.question and not command:
        out.append(replace(clause, negated=not clause.negated))
        if language.evidential:
            out += [replace(clause, source=s) for s in ('', 'they say', 'it seems') if s != clause.source]
    if not clause.negated and not clause.source and not command:
        out.append(replace(clause, question=not clause.question))
    if language.ongoing and clause.verb != 'be' and not command:
        out.append(replace(clause, ongoing=not clause.ongoing))
    if not command:
        out += [replace(clause, subject=p) for p in phrase_variants(language, clause.subject, vocabulary.nouns)]
    if isinstance(clause.object, str):
        out += [replace(clause, object=a) for a in vocabulary.adjectives if a != clause.object]
    elif clause.object:
        out += [replace(clause, object=p) for p in phrase_variants(language, clause.object, vocabulary.nouns) if not is_pronoun(p)]
        if not is_pronoun(clause.subject) and not clause.subject.relative:
            out.append(replace(clause, subject=clause.object, object=clause.subject))
    if clause.oblique:
        role, phrase = clause.oblique
        out += [replace(clause, oblique=(r, phrase)) for r in ROLES if r != role]
        out += [replace(clause, oblique=(role, p)) for p in phrase_variants(language, phrase, vocabulary.nouns) if simple(p)]
    return out


def ambiguous(language, target, text, rng):
    """Whether a clause near the target is written the same but means something else. Scripts that leave sounds out get a
    second round of changes."""
    meaning = english(target)
    shown = [target]
    near = clause_variants(language, target)
    loose = language.writing.type == 'abjad' or getattr(language.writing, 'bare', '') == 'drop' or language.writing.tonal and not language.writing.writes_tone
    if loose:
        for variant in rng.sample(near, min(12, len(near))):
            shown += clause_variants(language, variant)
    language.memo = {}
    try:
        return any(says(language, variant, order, text) and english(variant) != meaning for variant in near + shown for order in orders(language, variant))
    finally:
        language.memo = None


def says(language, clause, order, text):
    """Whether `text` is how the language writes a clause. It stops at the first word that differs."""
    writing, at = language.writing, 0
    for i, word in enumerate(realize(language, clause, order)[0]):
        if word.written is None:
            word.written = writing.spell(word)
        piece = writing.divider + word.written if i else word.written
        if not text.startswith(piece, at):
            return False
        at += len(piece)
    return text[at:] == question_mark(language, clause.question)


# describing a language

def describe(language, name, host):
    marker = language.markers[name]
    form = language.show(marker.form) if marker.place not in ('tone change',) else ''
    place = marker.place
    if place == 'both sides':
        return f'by {form}- and -{language.show(marker.other)} on both sides of the root'
    return {
        'prefix': f'with the prefix {form}-', 'suffix': f'with the suffix -{form}', 'before': f'with the word "{form}" before the {host}',
        'after': f'with the word "{form}" after the {host}', 'infix': f'by putting -{form}- inside the root, right before its first vowel',
        'vowel change': 'by changing the root\'s vowels to ' + (f'{language.show(marker.form[:1])}, then {language.show(marker.form[1:])} (all later ones too)' + (', keeping their tones' if language.tones else '')
                                                               if len(marker.form) > 1 else form + (', keeping their tones' if language.tones else '')),
        'tone change': 'by giving the root\'s last vowel the tone ' + next((k for k, v in TONES.items() if place == 'tone change' and v == marker.form[0]), ''),
        'full copy': 'by saying the whole word so far twice', 'first syllable copied': 'by repeating the start of the word, up to its first vowel',
        'start': f'with the word "{form}" at the start of the sentence', 'end': f'with the word "{form}" at the end of the sentence',
        'second': f'with the word "{form}" after the first part of the sentence', 'word': f'with the word "{form}"'}[place]


def listing(language, prefix_name, names):
    out = []
    for name in names:
        marker = language.markers.get(f'{prefix_name}:{name}')
        label = {'one': 'he, she or it', 'many': 'they'}.get(name, name)
        form = 'nothing' if marker is None else (language.show(marker.form) + '-' if marker.place == 'prefix' else '-' + language.show(marker.form))
        out.append(f'{label} {form}')
    return ', '.join(out)


def sketch(language):
    """A grammar complete enough to determine every sentence."""
    l, say = language, describe
    roles = {'S': 'subject', 'O': 'object', 'V': 'verb'}
    lines = [f'Grammar of {l.name}:']
    lines.append('- Word order is free: subject, object and verb may come in any order.' if l.free_order else
                 f"- Word order: {', '.join(roles[c] for c in l.order)}; without an object: {', '.join(roles[c] for c in l.order.replace('O', ''))}.")
    place = {'start': 'come first in the sentence', 'end': 'come last in the sentence', 'before verb': 'come right before the verb',
             'after verb': 'come right after the verb'}[l.oblique]
    lines.append(f'- Phrases with in, from, with, for and to {place}: ' + '; '.join(f"\"{r}\" is marked {say(l, r, 'noun phrase')}" for r in ROLES) + '.')
    if l.classes > 1:
        basis = {'sex': 'the glossary gives the class of each noun', 'animacy': 'class 1 is people and animals, class 2 everything else',
                 'arbitrary': 'the glossary gives the class of each noun'}[l.gender]
        lines.append(f'- Nouns belong to {l.classes} classes; {basis}.')
    if l.class_prefix:
        lines.append('- Every noun carries a prefix for its class, right on the root: ' + ', '.join(
            f"class {c + 1} {l.show(l.markers[f'class:{c + 1}'].form)}-" for c in range(l.classes)) + '.')
    agree = ''
    if l.concord:
        agree = " and agree with the noun's class: " + ', '.join(
            f"class {c + 1} " + (f"{l.show(l.markers[f'agreeing:{c + 1}'].form)}-" if l.class_prefix else f"-{l.show(l.markers[f'agreeing:{c + 1}'].form)}") for c in range(l.classes))
        agree += ', also in "the dog is big" (but not after I, we or you)'
    lines.append(f'- Adjectives come {l.adjective} the noun{agree}.')
    if l.plural == 'none':
        lines.append('- Nouns do not show plural; only a number does.')
    elif l.plural_by_class:
        lines.append('- Plural is marked by class: ' + '; '.join(f"class {c + 1} {say(l, f'plural:{c + 1}', 'noun phrase')}" for c in range(l.classes)) + '.')
    else:
        lines.append(f"- Plural is marked {say(l, 'plural', 'noun phrase')}.")
    if l.dual:
        lines.append(f"- Exactly two of something is marked {say(l, 'dual', 'noun phrase')}, with no word for two and no plural marking.")
    if l.few:
        lines.append(f"- \"A few\" is marked {say(l, 'few', 'noun phrase')}, with no plural marking.")
    still = '' if l.plural == 'none' else '; the noun is still marked as plural'
    lines.append(f'- Numbers come {l.numeral} the noun{still}.' + (
        ' After the number comes a counting word: ' + ', '.join(f"{l.show(l.markers[f'counting {k}'].form)} for {k}" for k in ('people', 'animals', 'things')) + '.'
        if l.classifiers else ''))
    if l.base != 'few' and l.vocabulary.larger:
        linked = f' with the word "{l.show(l.markers["number link"].form)}" between them' if 'number link' in l.markers else ''
        first = 'the larger part first' if l.big_first else 'the smaller part first'
        teen = ' Eleven to nineteen are ten and a unit.' if l.base == 20 else ''
        lines.append(f'- Larger numbers are built on {english_number(l.base)}: three times {english_number(l.base)} is "three {english_number(l.base)}"; '
                     f'a remainder is added, {first}{linked}.{teen}')
    lines.append('- There is no word for "the" or "a"; a noun with nothing else is translated with "the".' if l.definite == 'none' else
                 f"- \"The\" is marked {say(l, 'definite', 'noun phrase')}; \"a\" is unmarked, and so is a noun that has a possessor.")
    lines.append(f"- \"This\" and \"these\" are \"{l.show(l.markers['this'].form)}\", \"that\" and \"those\" are \"{l.show(l.markers['that'].form)}\", {l.demonstrative} the noun.")
    possession = {'owner': "the possessor is marked", 'head': 'the possessed noun is marked'}
    how = l.possession.split()
    if how[0] in possession:
        text = f"{possession[how[0]]} {say(l, 'possession', 'noun phrase')}"
    else:
        text = f"the word \"{l.show(l.markers['possession'].form)}\" stands between them" if l.possession == 'word' else 'nothing else marks it'
    lines.append(f"- A possessor (\"the king's dog\") comes {l.possessor} the possessed noun and keeps its own marking; {text}.")
    if l.own != 'none':
        lines.append('- "My", "our" and "your" are endings on the possessed noun instead: '.replace('endings', 'prefixes' if l.own == 'prefix' else 'suffixes')
                     + listing(l, 'own', l.pronouns) + '.')
    case = {
        'accusative': [('object', 'The object is marked {}')], 'ergative': [('agent', 'The subject of a verb that has an object is marked {}; other subjects are unmarked')],
        'tripartite': [('agent', 'The subject of a verb that has an object is marked {}'), ('object', 'The object is marked {}; other subjects are unmarked')],
        'marked nominative': [('subject', 'Every subject is marked {}; objects are unmarked')],
        'active': [('agent', 'The subject is marked {} if the verb has an object or is something one does on purpose (marked "does" in the glossary); other subjects are unmarked')],
        'split': [('agent', 'In the past, the subject of a verb that has an object is marked {}'), ('object', 'In other tenses the object is marked {} instead')],
        'none': []}[l.case]
    lines += [f"- {text.format(say(l, name, 'noun phrase'))}." for name, text in case]
    if l.definite_objects_only and 'object' in l.markers:
        lines.append('- Only an object with "the", "this", "that" or a possessor gets the object marking.')
    if len(l.tenses) == 1:
        lines.append('- Verbs do not show tense; translate them with the present.')
    else:
        names = {'past': 'Past tense', 'yesterday': 'Recent past ("yesterday", which has no word of its own)', 'long ago': 'Distant past ("long ago", which has no word of its own)',
                 'future': 'Future tense'}
        lines.append('- ' + '; '.join(f"{names[t]} is marked {say(l, t, 'verb')}" for t in l.tenses[1:]) + '; the present is unmarked.')
    if l.ongoing:
        lines.append(f"- An action in progress (\"is seeing\") is marked {say(l, 'ongoing', 'verb')}.")
    lines.append(f"- Negation is marked {say(l, 'negation', 'verb')}.")
    if l.evidential:
        lines.append(f"- \"They say that\" is marked {say(l, 'they say', 'verb')}; \"it seems that\" {say(l, 'it seems', 'verb')}.")
    names = {'person': [*l.pronouns, 'one'] + ([] if l.plural == 'none' else ['many']), 'number': ['plural'], 'class': [f'class {c + 1}' for c in range(l.classes)]}[l.index_kind]
    if l.index_alignment == 'ergative':
        lines.append(f'- The verb shows who acts on an object: {listing(l, "subject", names)}. Another set shows the object, or the subject when there is no object: {listing(l, "object", names)}.')
    else:
        for role in ('subject', 'object'):
            if getattr(l, f'{role}_index') != 'none':
                lines.append(f'- The verb agrees with its {role}: {listing(l, role, names)}.')
    if l.index_kind == 'class' and (l.subject_index != 'none' or l.object_index != 'none'):
        lines.append('- The verb takes no class ending for I, we or you.')
    if l.drop and l.shows_person:
        lines.append('- "I", "we" and "you" as subjects are left out, since the verb shows them (but not with "be").')
    if l.incorporation:
        lines.append('- A single object with "a" and no other words loses its marking and is joined to the front of the verb root as one word; the verb then counts as having no object. This does not happen inside relative clauses.')
    lines.append('- A command ("Take the cup.") leaves out "you", and the verb takes no tense and no ending for the subject; '
                 + ('nothing else marks it.' if l.command == 'none' else f"it is marked {say(l, 'command', 'verb')}."))
    link = {name: f'"{l.show(l.markers[name].form)}"' for name in JOINING + SUBORDINATING}
    lines.append(f"- Two clauses, each built like a sentence of its own, can be joined. {link['and']} (and) and {link['but']} (but) stand between them. {link['because']} (because), "
                 f"{link['when']} (when) and {link['if']} (if) stand at the {'start' if l.subordinator == 'before' else 'end'} of their clause, and that clause comes "
                 + ('first.' if l.subordinate_first else 'last.'))
    irregular = [name for name, _ in l.irregular]
    if irregular:
        lines.append('- Irregular forms in the glossary replace the root together with its plural or past marking; other markers attach to them as usual.')
    if l.evidential and l.negation == l.evidential_place and l.negation in ('start', 'end'):
        lines.append('- In a sentence with both, the word for "they say that" or "it seems that" stands outside the word for negation.')
    if l.index_kind == 'number' and (l.subject_index != 'none' or l.object_index != 'none'):
        lines.append('- "We" counts as plural; "you" always means one person.')
    lines.append({'none': '- A yes/no question looks like a statement with a question mark.', 'verb first': '- In a yes/no question the verb comes first.'}.get(l.question)
                 or f"- A yes/no question is marked {say(l, 'question', 'verb')}.")
    lines.append('- "Be" is a verb' + (', but is left out of present statements that are not negated' + (' or reported' if l.evidential else '') + '.' if l.copula == 'zero' else '.')
                 + ' What something is stands where an object would, without object marking.')
    if l.relatives:
        lines.append('- Relative clauses ("the dog that saw a cat", "the cat that the dog saw") leave out the shared noun and otherwise keep the usual order and marking. They have the word '
                     f"\"{l.show(l.markers['relative'].form)}\" at their {'start' if l.relativizer == 'before' else 'end'} and come {l.relative} the noun phrase they describe.")
    lines.append('- Inside a noun phrase, from the noun outward: adjective, number, this or that, possessor; marker words go outside all of these.')
    parts = {'number': 'plural (or two, or a few)', 'case': 'subject, object, in, from, with, for, to', 'definite': 'the', 'possession': 'possession', 'own': 'my, our, your',
             'tense': 'tense or command', 'ongoing': 'in progress', 'negation': 'negation', 'subject': 'subject ending', 'object': 'object ending', 'source': 'they say, it seems',
             'question': 'question'}
    lines.append('- Changes inside the root come first. Then endings, prefixes and marker words attach from the root outward in this order. Nouns: '
                 + '; '.join(parts[s] for s in l.noun_slots) + '. Verbs: ' + '; '.join(parts[s] for s in l.verb_slots) + '.')
    text = {'delete': 'a suffix that starts with a vowel follows a vowel, the first vowel is dropped (unless it is the whole word part)',
            'glide': f"a suffix that starts with a vowel follows a vowel, {l.glide and l.show([(l.glide, '')])} goes between them",
            'voice': 'a suffix that starts with a vowel follows ' + ', '.join(l.show([(a, '')]) for a in l.voiced) + ', that consonant becomes '
                     + ', '.join(l.show([(b, '')]) for b in l.voiced.values()),
            'insert': f"a suffix that starts with a consonant follows a consonant, {l.show([(l.epenthetic, l.tones[0] if l.tones else '')])} goes between them"}
    changes = [f'- When {text[rule]}.' for rule in l.rules.values() if rule]
    if changes:
        lines += changes + ['- These changes happen only before suffixes, never after prefixes.']
    if l.nasals:
        lines.append(f"- {l.show([('n', '')])} becomes {l.show([('m', '')])} before {', '.join(l.show([(c, '')]) for c in l.nasals)} wherever a prefix, a suffix or a repeated part is joined.")
    if l.harmony:
        low, high = l.harmony['A'], l.harmony['I']
        front = [l.show([(v, '')]) for v in l.vowels if has(v, FRONT)]
        lines.append(f"- Vowel harmony (before the changes above): in prefixes and suffixes, A is {l.show([(low[1], '')])} and I is {l.show([(high[1], '')])} when the last vowel of the root, "
                     f"with any change inside it, is {', '.join(front)}; otherwise A is {l.show([(low[0], '')])} and I is {l.show([(high[0], '')])}.")
    return lines


def dictionary_form(language, lemma, form=None, used=None):
    """A root as the glossary shows it: the transcription, and the script if it is not Latin."""
    words = world()['words']
    category = words['nouns'][lemma][1] if lemma in words['nouns'] else 'verb' if lemma in words['verbs'] or lemma == 'be' else 'adjective' \
        if lemma in words['adjectives'] else None
    word = Word(lemma, category, lemma, form or language.roots[lemma])
    word.changed = form is not None
    spoken = language.show(word.segments())
    return spoken if language.script == 'latin' else f'{spoken} {language.writing.spell(word, used)}'


def glossary(language, lemmas, used=None):
    entries = []
    words = world()['words']
    for lemma in lemmas:
        notes = []
        if lemma in language.class_of and language.classes > 1 and language.gender != 'animacy':
            notes.append(f'class {language.class_of[lemma] + 1}')
        if language.case == 'active' and words['verbs'].get(lemma, {'frames': {}})['frames'].get('alone') == 'act':
            notes.append('does')
        for feature in ('plural', 'past'):
            if (lemma, feature) in language.irregular:
                notes.append(f'{feature} {dictionary_form(language, lemma, language.irregular[(lemma, feature)], used)}')
        name = english_number(int(lemma[1:])) if lemma.startswith('#') else lemma
        entries.append(f'{name} = {dictionary_form(language, lemma, None, used)}' + (f" ({', '.join(notes)})" if notes else ''))
    return 'Glossary: ' + ', '.join(entries)


def glossary_lemmas(language):
    vocabulary = language.vocabulary
    numbers = [n for n in language.number_words() if n <= 4 or vocabulary.larger]
    return [*vocabulary.nouns, *vocabulary.verbs, 'be', *vocabulary.adjectives, *language.pronouns, *(f'#{n}' for n in numbers)]


def writing_lines(language, used):
    """How the script works, for the signs in `used`."""
    if language.script == 'latin':
        return []
    name = {'maya': 'Maya glyphs'}.get(language.script, language.script.title())
    kind = {'alphabet': 'an alphabet', 'abjad': 'an abjad', 'abugida': 'an abugida', 'syllabary': 'a syllabary', 'hangul': 'syllable blocks', 'morphemes': 'signs for meaning',
            'maya': 'signs for words and sounds'}[language.writing.type]
    return [f'{language.name} is written in {name} ({kind}). Transcriptions are in IPA. ' + ' '.join(language.writing.key(used))]


# puzzles

def choose_examples(rng, language, target, needed, mode):
    """(clause, order) pairs. With examples only, they show every fact the target needs, each at most OVERLAP of them."""
    examples, covered, limit = [], set(), max(2, int(OVERLAP * len(needed)))
    meaning = english(target)
    while len(examples) < (3 if mode == 'grammar' else MIN_EXAMPLES) or mode == 'olympiad' and not needed <= covered:
        if len(examples) == MAX_EXAMPLES:
            return None
        best = None
        for _ in range(4 if mode == 'grammar' else 40):
            clause = near_clause(rng, language, target) if mode == 'olympiad' else random_clause(rng, language)
            order = shown_order(rng, language, clause)
            atoms = realize(language, clause, order)[1]
            if english(clause) == meaning or len(atoms & needed) > limit or any(clause == e for e, _ in examples):
                continue
            score = (len(atoms & (needed - covered)) if mode == 'olympiad' else 0, rng.random())
            if best is None or score > best[0]:
                best = (score, (clause, order), atoms)
        if best is None:
            return None
        examples.append(best[1])
        covered |= best[2]
    return examples


def near_clause(rng, language, target):
    """A random clause that borrows a piece of the target, so that examples cover it in reasonable number."""
    if target.then and rng.random() < 0.7:  # half of it, or its linking word between two others
        link, second = target.then
        half = rng.choice((replace(target, then=None), second, None))
        return near_clause(rng, language, half) if half else joined(random_simple_clause(rng, language), link, random_simple_clause(rng, language))
    clause = random_simple_clause(rng, language)
    if target.tense == 'command':
        return as_command(clause) if rng.random() < 0.3 else clause
    roll = rng.random()
    if roll < 0.25 and not (isinstance(target.subject, Phrase) and target.subject.relative):
        if clause.verb != 'be' and (not isinstance(clause.object, Phrase) or clause.object.noun != target.subject.noun):
            clause = replace(clause, subject=target.subject)
    elif roll < 0.4 and target.oblique and clause.verb not in language.vocabulary.giving and clause.verb != 'be':
        clause = replace(clause, oblique=target.oblique) if target.oblique[0] != 'to' else clause
    elif roll < 0.55:
        clause = replace(clause, tense=target.tense, negated=target.negated and not clause.question, ongoing=target.ongoing and clause.verb != 'be')
    return clause


def held_out(language):
    """Why a language belongs to the test split, or an empty list."""
    reasons = []
    if ('free' if language.free_order else language.order, language.case) in HELD_OUT_ORDERS:
        reasons.append('word order and case')
    if language.script in HELD_OUT_SCRIPTS:
        reasons.append('script')
    if language.origin and int(hashlib.sha256(language.origin['family'].encode()).hexdigest(), 16) % HELD_OUT_FAMILIES == 0:
        reasons.append('language family')
    if language.free_order and language.writing.type == 'abugida':
        reasons.append('free order in an abugida')
    return reasons


def typology(language):
    return {**{k: getattr(language, k) for k in KNOBS}, 'classes': language.classes, 'harmony': bool(language.harmony), 'tones': len(language.tones),
            'sound_rules': {k: v for k, v in language.rules.items() if v}, 'irregular_forms': len(language.irregular)}


def puzzle_from(language, mode, direction, target, target_order, rng):
    """A puzzle about one clause, or None."""
    words, needed = realize(language, target, target_order)
    used = {}
    text = write(language, words, used, target.question)
    if direction == 'to_english' and ambiguous(language, target, text, rng):
        return None
    examples = choose_examples(rng, language, target, needed, mode)
    if examples is None:
        return None
    rng.shuffle(examples)
    latin = language.script == 'latin'
    shown = []
    for i, (clause, order) in enumerate(examples, 1):
        spoken = realize(language, clause, order)[0]
        line = write(language, spoken, used, clause.question) + ('' if latin else f' ({speak(language, spoken)})')
        shown.append(f'{i}. {line} = {english(clause)}')
    for order in orders(language, target):
        sentence(language, target, order, used)
    if mode == 'grammar':
        words_shown = glossary(language, glossary_lemmas(language), used)
        lines = [f'Below is a short grammar of {language.name}, an invented language, followed by a glossary and example sentences.'
                 + ('' if latin else ' Forms in the grammar are in IPA transcription.'), '', *sketch(language),
                 *(f'- Writing: {w}' for w in writing_lines(language, used)), '', words_shown, '']
    else:
        notes = ([] if latin else writing_lines(language, used)) + usage_notes(language)
        lines = [f'Here are sentences in {language.name}, an invented language, with their English translations.' + (' ' + ' '.join(notes) if notes else ''), '']
    lines += shown
    scripted = '' if latin else ' in its own script'
    if direction == 'to_language':
        answers = sorted({sentence(language, target, o) for o in orders(language, target)})
        answer, source, goal = text, english(target), language.name + scripted
    elif direction == 'to_ipa':
        answers, answer, source, goal = [speak(language, words)], speak(language, words), text, 'IPA'
    else:
        answers, answer, source, goal = [english(target)], english(target), text, 'English'
    lines += ['', f'Translate into {goal}: {source}' if goal != 'IPA' else f'Write in IPA transcription: {source}', '',
              'Work it out step by step, then give only the translation inside <answer></answer>.']
    reasons = held_out(language)
    key = f'v2:{language.seed}:{mode}:{direction}:{language.script}'
    return {'id': hashlib.sha256(key.encode()).hexdigest()[:16], 'seed': language.seed, 'mode': mode, 'script': language.script, 'direction': direction,
            'split': 'test' if reasons else 'train', 'held_out': reasons, 'origin': language.origin['name'] if language.origin else None,
            'spaces': language.writing.divider != '', 'typology': typology(language), 'examples': len(examples), 'prompt': '\n'.join(lines),
            'answer': answer, 'answers': answers, 'ipa': speak(language, words), 'gloss': gloss(words), 'english': english(target)}


def usage_notes(language):
    """What a reader of examples alone could not know about the English side."""
    notes = []
    if language.definite == 'none':
        notes.append('It has no word for "the" or "a"; use "the".')
    if len(language.tenses) == 1:
        notes.append('Its verbs do not show tense; use the present.')
    return notes


def build_puzzle(seed, mode, direction=None, script=None, world_kind='mixed', language=None):
    """One puzzle, or None when the seed gives none. mode: grammar | olympiad (examples only)."""
    try:
        found = random_language(seed, world_kind, script, language=language)
        rng = pick(seed, 'puzzle')
        direction = direction or rng.choice(('to_language', 'to_english'))
        target = random_clause(rng, found)
        return puzzle_from(found, mode, direction, target, shown_order(rng, found, target), rng)
    except Exhausted:
        return None


# pairs of languages that differ in one rule, so that only reading the grammar tells their answers apart

def flips(language):
    """Changes to one knob that could show in a sentence."""
    other_side = {'before': 'after', 'after': 'before', 'prefix': 'suffix', 'suffix': 'prefix', 'start': 'end', 'end': 'start'}
    out = [{'order': o} for o in ORDERS if o != language.order and not language.free_order]
    for name in ('adjective', 'numeral', 'demonstrative', 'possessor', 'relative', 'relativizer', 'adposition', 'case_place', 'plural', 'definite', 'past', 'future',
                 'negation', 'subject_index', 'object_index', 'question', 'command', 'subordinator'):
        value = language.knobs[name]
        if value in other_side and getattr(language, name) == value:
            out.append({name: other_side[value]})
    if language.case in ('accusative', 'ergative'):
        out.append({'case': {'accusative': 'ergative', 'ergative': 'accusative'}[language.case]})
    return out


def can_say(language, clause):
    """Whether a clause drawn for one twin has a form in the other: a change of word order can cost a language its relative clauses."""
    return (language.relatives or is_pronoun(clause.subject) or not clause.subject.relative) and (not clause.then or can_say(language, clause.then[1]))


def build_twins(seed, mode='grammar', script=None, world_kind='mixed'):
    """Two puzzles with the same English sentence in two languages that differ in a single rule, or None."""
    try:
        first = random_language(seed, world_kind, script)
        rng = pick(seed, 'twins')
        options = flips(first)
        if not options:
            return None
        change = rng.choice(options)
        second_language = random_language(seed, world_kind, script, change=change)
        for _ in range(60):
            target = random_clause(rng, first)
            order = shown_order(rng, first, target)
            if can_say(second_language, target) and sentence(first, target, order) != sentence(second_language, target, order):
                pair = [puzzle_from(l, mode, 'to_language', target, order, pick(seed, 'twin examples')) for l in (first, second_language)]
                if None in pair:
                    return None
                for puzzle, value in zip(pair, (first.knobs, second_language.knobs)):
                    puzzle['twin_rule'] = {name: value[name] for name in change}
                return pair
    except Exhausted:
        pass
    return None


# lessons: a document about a language, and closed-book tasks in it

def translation_task(language, clause, order, used):
    """A closed-book task into the language. `used` collects the signs its answers need, for the key."""
    words = realize(language, clause, order)[0]
    return {'task': 'to_language', 'english': english(clause), 'text': write(language, words, used, clause.question), 'ipa': speak(language, words), 'gloss': gloss(words),
            'prompt': f'Translate into {language.name}: {english(clause)}\n\n{CLOSED_BOOK}', 'answers': sorted({sentence(language, clause, o, used) for o in orders(language, clause)})}


def lesson_mix(english=0.2):
    """How often each kind of task comes up. Some need the words and the grammar, some only the one or the other."""
    shares = {'to_language': 3, 'to_english': 3, 'text': 2, 'to_ipa': 1, 'words': 3, 'to_language_words_given': 2, 'to_english_words_given': 2}
    return {**{kind: share * (1 - english) / sum(shares.values()) for kind, share in shares.items()}, 'english': english}


def word_list(language, words, used):
    """The glossary lines for the words of one sentence, in alphabetical order: their order in the sentence would give the grammar away."""
    lemmas = dict.fromkeys(w.lemma for w in words if w.lemma)
    lemmas.update(dict.fromkeys(m[0] for w in words for m in w.morphs if m[2] == 'root' and m[0] in language.roots))  # a noun inside a verb
    return glossary(language, sorted(lemmas), used).replace('Glossary', 'Words', 1)


def with_words(language, task, words, used):
    """The same task with its words given, so that only the grammar has to be known."""
    return {**task, 'task': f"{task['task']}_words_given", 'prompt': task['prompt'].replace(CLOSED_BOOK, f'{word_list(language, words, used)}\n\n{CLOSED_BOOK}')}


def recall_task(rng, language, used, count=8):
    """Some of the glossary, asked for without the document: only the words have to be known."""
    lemmas = rng.sample(glossary_lemmas(language), count)
    names = [english_number(int(lemma[1:])) if lemma.startswith('#') else lemma for lemma in lemmas]
    forms = [dictionary_form(language, lemma, None, used).split(' ', 1)[-1] for lemma in lemmas]
    return {'task': 'words', 'english': ', '.join(names), 'text': ', '.join(forms), 'answers': [', '.join(forms)],
            'prompt': f"Give the {language.name} words for: {', '.join(names)}\n\n{CLOSED_BOOK}"}


def build_lesson(seed, tasks=24, size=4, mix=None, script=None, world_kind='mixed', language=None, change=None, must=()):
    """One language: the document an adapter-writing network reads, and tasks that do not repeat it. None if the seed fails. `must` holds
    (clause, order) pairs that become translations into the language, in place of as many random tasks."""
    from .plain_english import english_task
    mix = mix or lesson_mix()
    try:
        found = random_language(seed, world_kind, script, size, language, change)
    except Exhausted:
        return None
    rng = pick(seed, 'lesson')
    used, seen = {}, {english(clause) for clause, _ in must}

    def new_clause():
        while True:
            clause = random_clause(rng, found)
            if english(clause) not in seen:
                seen.add(english(clause))
                return clause, shown_order(rng, found, clause)
    shown = []
    latin = found.script == 'latin'
    for i in range(12):
        clause, order = new_clause()
        words = realize(found, clause, order)[0]
        shown.append(f"{i + 1}. {write(found, words, used, clause.question)}{'' if latin else f' ({speak(found, words)})'} = {english(clause)}")
    items = []
    kinds = rng.choices(list(mix), list(mix.values()), k=max(0, tasks - len(must)))
    for kind in kinds:
        if kind == 'english':
            items.append({'task': 'english', **english_task(rng)})
            continue
        if kind == 'words':
            items.append(recall_task(rng, found, used))
            continue
        given, kind = kind.endswith('_words_given'), kind.removesuffix('_words_given')
        if kind == 'text':
            lines = []
            for _ in range(4):
                clause, order = new_clause()
                lines.append(sentence(found, clause, order, used))
            items.append({'task': 'text', 'text': '\n'.join(lines)})
            continue
        for _ in range(20):
            clause, order = new_clause()
            words = realize(found, clause, order)[0]
            text = write(found, words, used, clause.question)
            if kind != 'to_english' or not ambiguous(found, clause, text, rng):
                break
        else:
            continue
        if kind == 'to_language':
            task = translation_task(found, clause, order, used)
            items.append(with_words(found, task, words, used) if given else task)
            continue
        item = {'task': kind, 'english': english(clause), 'text': text, 'ipa': speak(found, words), 'gloss': gloss(words)}
        if kind == 'to_english':
            item.update(prompt=f'Translate from {found.name} into English: {text}\n\n{CLOSED_BOOK}', answers=[english(clause)])
        else:
            item.update(prompt=f'Write this {found.name} sentence in IPA: {text}\n\n{CLOSED_BOOK}', answers=[speak(found, words)])
        items.append(with_words(found, item, words, used) if given else item)
    for i, (clause, order) in enumerate(must):  # every other one with its words, if the mix has such tasks at all
        task = translation_task(found, clause, order, used)
        items.append(with_words(found, task, realize(found, clause, order)[0], used) if i % 2 and 'to_language_words_given' in mix else task)
    words_shown = glossary(found, glossary_lemmas(found), used)
    document = '\n'.join([*sketch(found), *(f'- Writing: {w}' for w in writing_lines(found, used)), '', words_shown, '', 'Examples:', *shown])
    reasons = held_out(found)
    return {'seed': seed, 'language': found.name, 'origin': found.origin['name'] if found.origin else None, 'script': found.script,
            'spaces': found.writing.divider != '', 'split': 'test' if reasons else 'train', 'held_out': reasons, 'typology': typology(found), 'document': document, 'tasks': items}


def contrasts(first, second, rng, count):
    """(clause, order) pairs whose translation the one different rule changes: the same English, with a different right answer in each
    language. None if the rule hardly ever shows."""
    found, seen = [], set()
    for _ in range(40 * count):
        clause = random_clause(rng, first)
        order = shown_order(rng, first, clause)
        if english(clause) in seen or not can_say(second, clause):
            continue
        answers = [{sentence(language, clause, o) for o in orders(language, clause)} for language in (first, second)]
        if not answers[0] & answers[1]:
            seen.add(english(clause))
            found.append((clause, order))
            if len(found) == count:
                return found
    return None


def build_twin_lessons(seed, contrast=0.3, **options):
    """Two lessons on languages that differ in one rule. `contrast` is the share of tasks that are the same English sentence with a
    different right answer in each, so one adapter cannot do both, and neither can a network that skips the rule when it reads."""
    size, world_kind, script = options.get('size', 4), options.get('world_kind', 'mixed'), options.get('script')
    try:
        first = random_language(seed, world_kind, script, size)
        changes = flips(first)
        if not changes:
            return None
        change = pick(seed, 'twins').choice(changes)
        second = random_language(seed, world_kind, script, size, change=change)
    except Exhausted:
        return None
    must = contrasts(first, second, pick(seed, 'contrasts'), max(1, round(contrast * options.get('tasks', 24))))
    if must is None:
        return None
    pair = [build_lesson(seed, must=must, **options), build_lesson(seed, change=change, must=must, **options)]
    if None in pair:
        return None
    for lesson in pair:
        lesson['contrasts'] = len(must)
        lesson['twin_rule'] = {name: lesson['typology'][name] for name in change}
    return pair


# grading

PUNCTUATION = str.maketrans({c: ' ' for c in '.,!?;:"“”«»()[]{}…—–-/\\*_|·᛫፡𐤟𐎟𐏐𐄁⁚⸱𐩽࠰。、！？'})
APOSTROPHES = str.maketrans({'\u2019': "'", '\u2018': "'", '\u02bc': "'", '`': "'"})
FOLD = str.maketrans({'ך': 'כ', 'ם': 'מ', 'ן': 'נ', 'ף': 'פ', 'ץ': 'צ', 'ک': 'ك', 'ی': 'ي', 'ى': 'ي', 'ς': 'σ', 'g': 'ɡ', 'ـ': None})


def normalize(text, spaces=True):
    """Text as the grader compares it. Unlike version one's, this keeps the marks that carry meaning: tones, vowel signs,
    vowel killers. Only Hebrew and Arabic reading aids, invisible characters, case and punctuation go."""
    text = ''.join(unicodedata.normalize('NFKC', c) if '\ufb1d' <= c <= '\ufefc' or '\uff01' <= c <= '\uff5e' else c for c in text)
    text = unicodedata.normalize('NFC', text.lower()).translate(APOSTROPHES).translate(FOLD).translate(PUNCTUATION)
    text = ''.join(c for c in text if unicodedata.category(c) != 'Cf' and not ('\u0591' <= c <= '\u05c7' or '\u064b' <= c <= '\u065f'))
    return unicodedata.normalize('NFC', ('' if not spaces else ' ').join(text.split()))  # again: closing a gap can bring marks together


def check(puzzle, response):
    """True when the last <answer> in the response matches an accepted answer."""
    found = ANSWER.findall(response)
    spaces = puzzle.get('spaces', True) or puzzle.get('direction') in ('to_english', 'to_ipa')
    return bool(found) and normalize(found[-1], spaces) in {normalize(a, spaces) for a in puzzle['answers']}


def puzzles(start, count, mode='both', direction=None, script=None, world_kind='mixed'):
    """Yield built puzzles, and None for each seed that gave none."""
    seed = start
    while count:
        puzzle = build_puzzle(seed, mode if mode != 'both' else ('olympiad', 'grammar')[seed % 2], direction, script, world_kind)
        seed += 1
        count -= puzzle is not None
        yield puzzle


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {name: sub.add_parser(name) for name in ('sample', 'build', 'lessons', 'selftest', 'list')}
    for name in ('sample', 'build', 'lessons', 'selftest'):
        commands[name].add_argument('--script', choices=sorted(world()['scripts']))
        commands[name].add_argument('--world', choices=('mixed', 'real', 'wild'), default='mixed')
    for name in ('sample', 'build'):
        commands[name].add_argument('--mode', choices=('olympiad', 'grammar') + (('both', 'twins') if name == 'build' else ('twins',)), default='grammar' if name == 'sample' else 'both')
        commands[name].add_argument('--direction', choices=('to_language', 'to_english', 'to_ipa'))
    commands['sample'].add_argument('--seed', type=int, default=1)
    commands['sample'].add_argument('--language', help='a real language by name, such as "Classic Maya"; see the list command')
    for name, count in (('build', 1000), ('lessons', 100), ('selftest', 300)):
        commands[name].add_argument('--count', type=int, default=count)
        commands[name].add_argument('--start', type=int, default=10**7)
    for name in ('build', 'lessons'):
        commands[name].add_argument('--out', type=Path, required=True)
    commands['lessons'].add_argument('--tasks', type=int, default=24)
    commands['lessons'].add_argument('--size', type=int, default=4, help='how many words of each kind; 4 gives a dictionary of about 80')
    commands['lessons'].add_argument('--english', type=float, default=0.2, help='share of tasks in plain English')
    commands['lessons'].add_argument('--twins', type=float, default=0.3, help='share of languages that come as a pair differing in one rule')
    args = parser.parse_args()

    if args.command == 'list':
        for language in world()['languages']:
            print(f"{language['name']} ({language['family']}{', historical' if language['historical'] else ''}{', ' + language['script'] if language['script'] else ''})")
        print('\nScripts:', ', '.join(world()['scripts']))
    elif args.command == 'sample':
        seed, found = args.seed, None
        while found is None:
            found = build_twins(seed, 'grammar', args.script, args.world) if args.mode == 'twins' else build_puzzle(
                seed, args.mode, args.direction, args.script, args.world, args.language)
            seed += 1
        for puzzle in found if isinstance(found, list) else [found]:
            print(puzzle['prompt'], '\n\nANSWERS:', puzzle['answers'][:3], '\nIPA:', puzzle['ipa'], '\nGLOSS:', puzzle['gloss'], '\nFROM:', puzzle['origin'], '\n')
    elif args.command == 'build':
        started, kept, tried, seed = time.time(), [], 0, args.start
        with open(args.out, 'w', encoding='utf-8') as f:
            while len(kept) < args.count:
                if args.mode == 'twins':
                    found = build_twins(seed, 'grammar', args.script, args.world) or []
                else:
                    mode = args.mode if args.mode != 'both' else ('olympiad', 'grammar')[seed % 2]
                    puzzle = build_puzzle(seed, mode, args.direction, args.script, args.world)
                    found = [puzzle] if puzzle else []
                seed, tried = seed + 1, tried + 1
                for puzzle in found:
                    f.write(json.dumps(puzzle, ensure_ascii=False) + '\n')
                    kept.append((puzzle['script'], puzzle['split'], puzzle['mode'], puzzle['origin'] is not None))
        print(json.dumps({'built': len(kept), 'seeds_tried': tried, 'scripts': len({k[0] for k in kept}), 'split': Counter(k[1] for k in kept), 'mode': Counter(k[2] for k in kept),
                          'from_real_languages': sum(k[3] for k in kept), 'seconds': round(time.time() - started, 1)}, indent=2))
    elif args.command == 'lessons':
        started, done, seed, counts = time.time(), 0, args.start, Counter()
        mix = lesson_mix(args.english)
        options = dict(tasks=args.tasks, size=args.size, mix=mix, script=args.script, world_kind=args.world)
        with open(args.out, 'w', encoding='utf-8') as f:
            while done < args.count:
                pair = pick(seed, 'pair').random() < args.twins
                found = build_twin_lessons(seed, **options) if pair else [build_lesson(seed, **options)]
                seed += 1
                for lesson in found or []:
                    if lesson:
                        f.write(json.dumps(lesson, ensure_ascii=False) + '\n')
                        counts.update(t['task'] for t in lesson['tasks'])
                        done += 1
        print(json.dumps({'languages': done, 'tasks': counts, 'seconds': round(time.time() - started, 1)}, indent=2))
    else:
        print(json.dumps(selftest(args.count, args.start, args.script, args.world), indent=2, ensure_ascii=False))


def selftest(count, start, script=None, world_kind='mixed'):
    """Build puzzles twice, grade right and wrong answers, and look for a second meaning of every text to translate."""
    out = {'puzzles': 0, 'seeds_without_one': 0, 'rebuilt_the_same': True, 'right_answers_accepted': True, 'wrong_answers_rejected': True,
           'into_english': 0, 'with_a_second_meaning': 0, 'scripts': set(), 'real_languages': set()}
    for puzzle in puzzles(start, count, script=script, world_kind=world_kind):
        if puzzle is None:
            out['seeds_without_one'] += 1
            continue
        out['puzzles'] += 1
        out['scripts'].add(puzzle['script'])
        out['real_languages'].add(puzzle['origin'])
        out['rebuilt_the_same'] &= build_puzzle(puzzle['seed'], puzzle['mode'], script=script, world_kind=world_kind) == puzzle
        out['right_answers_accepted'] &= all(check(puzzle, f'so\n<answer>{a}</answer>') for a in puzzle['answers'])
        out['wrong_answers_rejected'] &= not check(puzzle, f"<answer>{puzzle['answer']} {puzzle['answer'].split()[0]}</answer>")
        if puzzle['direction'] == 'to_english':
            out['into_english'] += 1
            language = random_language(puzzle['seed'], world_kind, script)
            rng = pick(puzzle['seed'], 'puzzle')
            rng.choice(('to_language', 'to_english'))
            target = random_clause(rng, language)
            text, meaning = sentence(language, target, shown_order(rng, language, target)), english(target)
            rng = pick(puzzle['seed'], 'search')
            for _ in range(1500):
                other = random_clause(rng, language)
                if english(other) != meaning and sentence(language, other, shown_order(rng, language, other)) == text:
                    out['with_a_second_meaning'] += 1
                    break
    return {**out, 'scripts': len(out['scripts']), 'real_languages': len(out['real_languages'] - {None})}


if __name__ == '__main__':
    main()
