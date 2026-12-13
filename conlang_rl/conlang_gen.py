"""Procedurally generated languages and translation puzzles whose answers a program computes exactly.

Every puzzle draws a fresh language: sounds, word order or free order, case, noun classes, irregular forms,
possession, numerals, yes/no questions, relative clauses, sound changes at suffix boundaries and vowel
harmony. Olympiad mode gives only example sentences, chosen so they determine the answer; grammar mode gives a
grammar sketch, a glossary and three examples. A language may instead be written in an abjad (Hebrew or Arabic
letters, consonants only), with its examples also given in Latin transcription.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import re
import statistics
import time
import unicodedata

ANIMATE = {'dog': 'dogs', 'cat': 'cats', 'child': 'children', 'woman': 'women', 'man': 'men', 'bird': 'birds',
           'farmer': 'farmers', 'king': 'kings', 'horse': 'horses', 'wolf': 'wolves'}
THINGS = {'stone': 'stones', 'river': 'rivers', 'tree': 'trees', 'house': 'houses', 'apple': 'apples', 'boat': 'boats'}
NOUNS = {**ANIMATE, **THINGS}
TRANSITIVE = {'see': ('sees', 'saw'), 'eat': ('eats', 'ate'), 'find': ('finds', 'found'),
              'carry': ('carries', 'carried'), 'follow': ('follows', 'followed'), 'hear': ('hears', 'heard')}
INTRANSITIVE = {'sleep': ('sleeps', 'slept'), 'run': ('runs', 'ran'), 'sing': ('sings', 'sang'),
                'fall': ('falls', 'fell'), 'swim': ('swims', 'swam')}
VERBS = {**TRANSITIVE, **INTRANSITIVE}
ADJECTIVES = ('big', 'small', 'old', 'red', 'quick', 'tired')
NUMERALS = {2: 'two', 3: 'three', 4: 'four'}
ORDERS = ('SOV', 'SVO', 'VSO', 'VOS', 'OVS', 'OSV')
PLACEMENTS = ('prefix', 'suffix', 'before', 'after')
HELD_OUT = {('OSV', 'ergative'), ('VOS', 'accusative'), ('OVS', 'none')}  # synthetic test-split typologies
VOWELS = 'aeiou'
VOICED = {'p': 'b', 't': 'd', 'k': 'g'}
SANDHI = {'VV': (None, 'delete', 'glide'), 'stopV': (None, 'voice'), 'CC': (None, 'epenthesis')}
MIN_EXAMPLES, MAX_EXAMPLES = 8, 16  # olympiad mode; grammar mode shows three
OVERLAP = 0.6  # the largest share of the target's facts one example may show
ANSWER = re.compile(r'<answer>(.*?)</answer>', re.S)
APOSTROPHES = str.maketrans({'\u2019': "'", '\u2018': "'", '\u02bc': "'", '`': "'"})  # curly and look-alike apostrophes
ABJADS = {  # one letter per consonant (y comes from the glide rule); vowels go unwritten
    'hebrew': {'letters': dict(zip('ptkbdgmnslrvzhwfy', 'פתכבדגמנסלרטזהושי')), 'carrier': 'א',
               'finals': {'כ': 'ך', 'מ': 'ם', 'נ': 'ן', 'פ': 'ף'}},
    'arabic': {'letters': dict(zip('ptkbdgmnslrvzhwfy', 'پتكبدگمنسلرڤزهوفي')), 'carrier': 'ا', 'finals': {}},
}
SCRIPT_FOLD = str.maketrans({'ך': 'כ', 'ם': 'מ', 'ן': 'נ', 'ף': 'פ', 'ץ': 'צ', 'ک': 'ك', 'ی': 'ي', 'ى': 'ي',
                             'ـ': None})  # final forms and look-alike letters compare equal; tatweel goes


class Exhausted(Exception):
    """A seed's sound inventory ran out of new word forms."""


@dataclass(frozen=True)
class Relative:
    verb: str  # transitive
    other: Phrase  # the clause's other participant, a simple phrase
    head_role: str  # subject | object: the head noun's role inside the relative clause
    tense: str  # past | present


@dataclass(frozen=True)
class Phrase:
    noun: str
    plural: bool
    definite: bool
    adjective: str | None = None
    count: int | None = None  # implies plural
    possessor: Phrase | None = None  # a simple phrase; a possessed phrase is never definite
    relative: Relative | None = None


@dataclass(frozen=True)
class Clause:
    subject: Phrase
    verb: str
    object: Phrase | None
    tense: str  # past | present | future
    negated: bool
    question: bool = False  # never negated


@dataclass
class Language:
    name: str
    order: str
    free_order: bool  # only with case marking
    adjective: str  # before | after the noun
    plural: str  # prefix | suffix | reduplication
    definite: str  # PLACEMENTS
    case: str  # none | accusative | ergative
    tense: str  # PLACEMENTS, shared by past and future
    negation: str  # PLACEMENTS
    agreement: str  # none | number | class: what the verb marks about its subject
    harmony: bool  # affix vowels A and I follow the root's last vowel
    classes: int  # 1 means no noun classes
    semantic_classes: bool  # class 1 is people and animals, class 2 things
    numeral_position: str
    numeral_plural: bool  # a noun with a number still takes plural marking
    possession: str  # genitive (suffix on the possessor) | possessed (suffix on its head) | word
    possessor_position: str
    question: str  # initial | final particle
    relative: bool  # relative clauses, only where case tells their two kinds apart
    relative_position: str
    relativizer_position: str
    sandhi: dict  # suffix-boundary context -> rule or None
    epenthetic: str
    noun_slots: tuple  # affix order, root outward
    verb_slots: tuple
    class_of: dict
    irregular: dict  # 'lemma:plural' or 'lemma:past' -> suppletive stem
    roots: dict  # English lemma -> root
    markers: dict  # marker name -> form
    script: str = 'latin'  # latin | a key of ABJADS

    def placement(self, slot):
        return {'plural': self.plural, 'case': 'suffix', 'definite': self.definite, 'tense': self.tense,
                'negation': self.negation, 'agreement': 'suffix', 'possessed': 'suffix', 'genitive': 'suffix'}[slot]


def plural_name(language, noun_class):
    return 'plural' if language.classes == 1 or language.plural == 'reduplication' else f'plural:{noun_class}'


def skeleton(form):
    return ''.join(c for c in form if c not in VOWELS + 'AI')


def write(word, script):
    """One word in an abjad: its consonants' letters, a carrier for a first vowel, final forms at the end."""
    abjad = ABJADS[script]
    letters = ([abjad['carrier']] if word[0] in VOWELS else []) + [abjad['letters'][c] for c in skeleton(word)]
    letters[-1] = abjad['finals'].get(letters[-1], letters[-1])
    return ''.join(letters)


def written(language, text):
    return text if language.script == 'latin' else ' '.join(write(w, language.script) for w in text.split())


def random_language(rng, script='latin'):
    vowels = 'aeiu' + ('o' if rng.random() < 0.5 else '')
    consonants = ''.join(rng.sample('ptkbdgmnslrvzhwf', rng.randint(7, 11)))
    shapes = rng.choice((('CV',), ('CV', 'CVC'), ('CV', 'V', 'CVC'), ('CVC', 'CV')))
    harmony = rng.random() < 0.5
    used, skeletons = set(), set()

    def unique(make):
        tries = 0
        while ((form := make()) in used or len(form) < 2
               or script != 'latin' and (not skeleton(form) or skeleton(form) in skeletons and tries < 60)):
            tries += 1  # an abjad shows only consonants: keep them distinct while the inventory allows
            if tries == 20_000:
                raise Exhausted
        used.add(form)
        skeletons.add(skeleton(form))
        return form

    def word(syllables):
        return unique(lambda: ''.join(''.join(rng.choice(consonants) if c == 'C' else rng.choice(vowels)
                                              for c in rng.choice(shapes)) for _ in range(syllables)))

    def affix():
        def make():
            form = ''.join(rng.choice(consonants) if c == 'C' else c for c in rng.choice(('CA', 'CI', 'AC', 'IC')))
            return form if harmony else ''.join(rng.choice(vowels) if c in 'AI' else c for c in form)
        return unique(make)

    case = rng.choice(('none', 'accusative', 'ergative'))
    free_order = case != 'none' and rng.random() < 0.25
    classes = rng.choice((1, 1, 2, 3))
    language = Language(
        name=word(2).capitalize(), order=rng.choice(ORDERS), free_order=free_order,
        adjective=rng.choice(('before', 'after')), plural=rng.choice(('prefix', 'suffix', 'reduplication')),
        definite=rng.choice(PLACEMENTS), case=case, tense=rng.choice(PLACEMENTS), negation=rng.choice(PLACEMENTS),
        agreement=rng.choice(('none', 'number', 'class') if classes > 1 else ('none', 'number')), harmony=harmony,
        classes=classes, semantic_classes=classes == 2 and rng.random() < 0.5,
        numeral_position=rng.choice(('before', 'after')), numeral_plural=rng.random() < 0.5,
        possession=rng.choice(('genitive', 'possessed', 'word')), possessor_position=rng.choice(('before', 'after')),
        question=rng.choice(('initial', 'final')), relative=case != 'none' and not free_order,
        relative_position=rng.choice(('before', 'after')), relativizer_position=rng.choice(('before', 'after')),
        sandhi={context: rng.choice(rules) for context, rules in SANDHI.items()}, epenthetic=rng.choice(vowels),
        noun_slots=tuple(rng.sample(('plural', 'case', 'definite'), 3)),
        verb_slots=tuple(rng.sample(('tense', 'negation', 'agreement'), 3)), class_of={}, irregular={},
        roots={lemma: word(rng.choice((1, 2, 2))) for lemma in (*NOUNS, *VERBS, *ADJECTIVES, *NUMERALS.values())},
        markers={}, script=script)
    for noun in NOUNS:
        language.class_of[noun] = ((0 if noun in ANIMATE else 1) if language.semantic_classes
                                   else rng.randrange(classes))
    if rng.random() < 0.5:
        for noun in rng.sample(sorted(NOUNS), 2):
            language.irregular[f'{noun}:plural'] = word(rng.choice((1, 2)))
        language.irregular[f'{rng.choice(sorted(VERBS))}:past'] = word(rng.choice((1, 2)))

    def add(name, placement):
        language.markers[name] = affix() if placement in ('prefix', 'suffix') else word(1)

    for noun_class in range(classes if language.plural != 'reduplication' else 0):
        add(plural_name(language, noun_class), language.plural)
    add('definite', language.definite)
    if case != 'none':
        add('case', 'suffix')
    for name in ('past', 'future'):
        add(name, language.tense)
    add('negation', language.negation)
    if language.agreement == 'number':
        add('agreement', 'suffix')
    for noun_class in range(classes if classes > 1 else 0):
        add(f'adjective:{noun_class}', 'suffix')
        if language.agreement == 'class':
            add(f'agreement:{noun_class}', 'suffix')
    add({'genitive': 'genitive', 'possessed': 'possessed', 'word': 'possession'}[language.possession],
        'word' if language.possession == 'word' else 'suffix')
    add('question', 'word')
    if language.relative:
        add('relative', 'word')
    return language


def first_syllable(root):
    return re.match('[^aeiou]*[aeiou]', root).group()


def harmonize(form, root, harmony):
    if not harmony:
        return form
    front = [v for v in root if v in VOWELS][-1] in 'ie'
    return form.replace('A', 'e' if front else 'a').replace('I', 'i' if front else 'u')


def boundary(left, right):
    if left in VOWELS and right in VOWELS:
        return 'VV'
    if left in VOICED and right in VOWELS:
        return 'stopV'
    if left not in VOWELS and right not in VOWELS:
        return 'CC'
    return None


def attach_suffix(language, stem, form, atoms):
    """Add a suffix, applying the language's rule for this kind of boundary."""
    context = boundary(stem[-1], form[0])
    if context is None:
        return stem + form
    rule = language.sandhi[context]
    atoms.add(('boundary', context, rule))
    if rule == 'delete':
        stem = stem[:-1]
    elif rule == 'glide':
        form = 'y' + form
    elif rule == 'voice':
        stem = stem[:-1] + VOICED[stem[-1]]
    elif rule == 'epenthesis':
        form = language.epenthetic + form
    return stem + form


def attach_prefix(language, stem, form, atoms):
    """Add a prefix. Boundary rules never apply here; a solver must have seen that where a suffix rule exists."""
    context = boundary(form[-1], stem[0])
    if context and language.sandhi[context]:
        atoms.add(('prefix boundary', context))
    return form + stem


def inflect(language, stem, features, slots, atoms):
    """Attach markers from the stem outward; return (words before, the word, words after)."""
    word, before, after, attached = stem, [], [], {side: [] for side in PLACEMENTS}
    for slot in slots:
        name = features.get(slot)
        if name is None:
            continue
        placement = language.placement(slot)
        if placement == 'reduplication':
            word, side, shown = attach_prefix(language, word, first_syllable(stem), atoms), 'prefix', 'reduplication'
        else:
            form = shown = harmonize(language.markers[name], stem, language.harmony)
            side = placement
            if placement == 'prefix':
                word = attach_prefix(language, word, form, atoms)
            elif placement == 'suffix':
                word = attach_suffix(language, word, form, atoms)
            elif placement == 'before':
                before.insert(0, form)
            else:
                after.append(form)
        atoms.add((name, shown))
        atoms.update(('stack', inner, slot) for inner in attached[side])
        attached[side].append(slot)
    return before, word, after


def adjective_word(language, adjective, noun_class, noun, atoms):
    root = language.roots[adjective]
    atoms.add(('root', adjective))
    if language.classes == 1:
        return root
    name = f'adjective:{noun_class}'
    form = harmonize(language.markers[name], root, language.harmony)
    atoms.update({(name, form), ('class', noun)})
    return attach_suffix(language, root, form, atoms)


def noun_phrase(language, phrase, case, atoms, genitive=False):
    noun_class = language.class_of[phrase.noun]
    stem = language.roots[phrase.noun]
    features = {'case': case, 'definite': 'definite' if phrase.definite else None,
                'possessed': 'possessed' if phrase.possessor and language.possession == 'possessed' else None,
                'genitive': 'genitive' if genitive else None}
    if phrase.plural and not (phrase.count and not language.numeral_plural):
        irregular = language.irregular.get(f'{phrase.noun}:plural')
        if irregular:
            stem = irregular
            atoms.add(('irregular', phrase.noun, 'plural'))
        else:
            features['plural'] = plural_name(language, noun_class)
            if features['plural'] != 'plural':
                atoms.add(('class', phrase.noun))
    before, word, after = inflect(language, stem, features, (*language.noun_slots, 'possessed', 'genitive'), atoms)
    atoms.add(('root', phrase.noun))
    core = [word]
    if phrase.adjective:
        adjective = adjective_word(language, phrase.adjective, noun_class, phrase.noun, atoms)
        core = [adjective, word] if language.adjective == 'before' else [word, adjective]
        atoms.update(('with adjective', slot) for slot, name in features.items() if name)
        atoms.add(('with adjective', 'bare'))
    if phrase.count:
        number = NUMERALS[phrase.count]
        atoms.update({('root', number), ('numeral', language.numeral_position, language.numeral_plural)})
        if phrase.adjective:
            atoms.add(('numeral with adjective',))
        core = [language.roots[number], *core] if language.numeral_position == 'before' else [*core, language.roots[number]]
    if phrase.possessor:
        owner = noun_phrase(language, phrase.possessor, None, atoms, genitive=language.possession == 'genitive')
        if language.possession == 'word':
            link = language.markers['possession']
            owner = [*owner, link] if language.possessor_position == 'before' else [link, *owner]
            atoms.add(('possession', link))
        atoms.add(('possessor', language.possessor_position, language.possession))
        if phrase.adjective or phrase.count:
            atoms.add(('possessor with modifiers',))
        core = [*owner, *core] if language.possessor_position == 'before' else [*core, *owner]
    words = [*before, *core, *after]
    if phrase.relative:
        clause = relative_clause(language, phrase, atoms)
        words = [*clause, *words] if language.relative_position == 'before' else [*words, *clause]
    return words


def verb_words(language, verb, tense, negated, subject, atoms):
    stem = language.roots[verb]
    features = {'tense': None if tense == 'present' else tense, 'negation': 'negation' if negated else None}
    if language.agreement == 'number' and subject.plural:
        features['agreement'] = 'agreement'
    elif language.agreement == 'class':
        features['agreement'] = f'agreement:{language.class_of[subject.noun]}'
        atoms.add(('class', subject.noun))
    irregular = language.irregular.get(f'{verb}:past') if tense == 'past' else None
    if irregular:
        stem, features['tense'] = irregular, None
        atoms.add(('irregular', verb, 'past'))
    before, word, after = inflect(language, stem, features, language.verb_slots, atoms)
    atoms.add(('root', verb))
    return [*before, word, *after]


def relative_clause(language, head, atoms):
    relative = head.relative
    if relative.head_role == 'subject':
        subject = head
        parts = {'O': noun_phrase(language, relative.other, 'case' if language.case == 'accusative' else None, atoms)}
    else:
        subject = relative.other
        parts = {'S': noun_phrase(language, relative.other, 'case' if language.case == 'ergative' else None, atoms)}
    parts['V'] = verb_words(language, relative.verb, relative.tense, False, subject, atoms)
    words = [w for role in language.order if role in parts for w in parts[role]]
    marker = language.markers['relative']
    atoms.update({('relative', relative.head_role), ('relative', marker),
                  ('relative order', language.relative_position, language.relativizer_position)})
    return [marker, *words] if language.relativizer_position == 'before' else [*words, marker]


def realize(language, clause, order=None):
    """The sentence in the language, and the facts a solver must have seen to produce it. A free-order
    language takes the order to show; a fixed-order one ignores it."""
    atoms = set()
    transitive = clause.object is not None
    subject = noun_phrase(language, clause.subject, 'case' if language.case == 'ergative' and transitive else None, atoms)
    object_ = noun_phrase(language, clause.object, 'case' if language.case == 'accusative' else None,
                          atoms) if transitive else []
    verb = verb_words(language, clause.verb, clause.tense, clause.negated, clause.subject, atoms)
    if language.free_order:
        order = order or ('SOV' if transitive else 'SV')
        atoms.add(('order', 'free'))
    else:
        order = language.order if transitive else language.order.replace('O', '')
        atoms.add(('order', order))
    parts = {'S': subject, 'O': object_, 'V': verb}
    words = [w for part in order for w in parts[part]]
    if clause.question:
        marker = language.markers['question']
        atoms.add(('question', marker, language.question))
        words = [marker, *words] if language.question == 'initial' else [*words, marker]
    return ' '.join(words), atoms


def orders(language, clause):
    if not language.free_order:
        return [None]
    return [''.join(p) for p in permutations('SOV' if clause.object else 'SV')]


def english_phrase(phrase, possessive=False):
    core = ([NUMERALS[phrase.count]] if phrase.count else []) + ([phrase.adjective] if phrase.adjective else []) \
        + [NOUNS[phrase.noun] if phrase.plural else phrase.noun]
    if phrase.possessor:
        words = [*english_phrase(phrase.possessor, possessive=True), *core]
    elif phrase.definite:
        words = ['the', *core]
    elif phrase.plural:
        words = core
    else:
        words = ['an' if core[0][0] in VOWELS else 'a', *core]
    if possessive:
        words[-1] += "'" if words[-1].endswith('s') else "'s"
    if phrase.relative:
        relative = phrase.relative
        third, past = VERBS[relative.verb]

        def form(subject):
            return past if relative.tense == 'past' else (relative.verb if subject.plural else third)
        words += ['that', *([form(phrase), *english_phrase(relative.other)] if relative.head_role == 'subject'
                            else [*english_phrase(relative.other), form(relative.other)])]
    return words


def english(clause):
    third, past = VERBS[clause.verb]
    singular = not clause.subject.plural
    subject = english_phrase(clause.subject)
    object_ = english_phrase(clause.object) if clause.object else []
    if clause.question:
        auxiliary = {'future': 'will', 'past': 'did', 'present': 'does' if singular else 'do'}[clause.tense]
        words, end = [auxiliary, *subject, clause.verb, *object_], '?'
    else:
        if clause.tense == 'future':
            verb = ['will', *(['not'] if clause.negated else []), clause.verb]
        elif clause.tense == 'past':
            verb = ['did', 'not', clause.verb] if clause.negated else [past]
        else:
            verb = (['does' if singular else 'do', 'not', clause.verb] if clause.negated
                    else [third if singular else clause.verb])
        words, end = [*subject, *verb, *object_], '.'
    text = ' '.join(words)
    return text[0].upper() + text[1:] + end


def random_vocabulary(rng):
    return {'animate': rng.sample(sorted(ANIMATE), 4), 'things': rng.sample(sorted(THINGS), 2),
            'transitive': rng.sample(sorted(TRANSITIVE), 3), 'intransitive': rng.sample(sorted(INTRANSITIVE), 2),
            'adjectives': rng.sample(ADJECTIVES, 3), 'numerals': rng.sample(sorted(NUMERALS), 2)}


def simple_phrase(rng, nouns):
    return Phrase(rng.choice(nouns), rng.random() < 0.4, rng.random() < 0.5)


def random_phrase(rng, language, vocabulary, nouns, with_relative):
    noun = rng.choice(nouns)
    count = rng.choice(vocabulary['numerals']) if rng.random() < 0.12 else None
    adjective = rng.choice(vocabulary['adjectives']) if rng.random() < 0.3 else None
    plural = bool(count) or rng.random() < 0.35
    possessor = relative = None
    roll = rng.random()
    if roll < 0.12:
        possessor = simple_phrase(rng, [n for n in vocabulary['animate'] if n != noun])
    elif with_relative and language.relative and roll < 0.25:
        role = rng.choice(('subject', 'object'))
        others = vocabulary['animate'] + ([] if role == 'object' else vocabulary['things'])
        relative = Relative(rng.choice(vocabulary['transitive']), simple_phrase(rng, [n for n in others if n != noun]),
                            role, rng.choice(('past', 'present')))
    return Phrase(noun, plural, possessor is None and rng.random() < 0.5, adjective, count, possessor, relative)


def random_clause(rng, language, vocabulary):
    subject = random_phrase(rng, language, vocabulary, vocabulary['animate'], with_relative=True)
    question = rng.random() < 0.15
    negated = not question and rng.random() < 0.25
    tense = rng.choice(('past', 'present', 'future'))
    if rng.random() < 0.6:
        nouns = [n for n in vocabulary['animate'] + vocabulary['things'] if n != subject.noun]
        return Clause(subject, rng.choice(vocabulary['transitive']),
                      random_phrase(rng, language, vocabulary, nouns, with_relative=False), tense, negated, question)
    return Clause(subject, rng.choice(vocabulary['intransitive']), None, tense, negated, question)


def shown_order(rng, language, clause):
    return ''.join(rng.sample('SOV' if clause.object else 'SV', 3 if clause.object else 2)) if language.free_order else None


def is_simple(phrase):
    return not (phrase.adjective or phrase.count or phrase.possessor or phrase.relative)


def phrase_variants(phrase, nouns, vocabulary):
    everything = vocabulary['animate'] + vocabulary['things']
    out = [replace(phrase, noun=n) for n in nouns if n != phrase.noun]
    if not phrase.count:
        out.append(replace(phrase, plural=not phrase.plural))
    if not phrase.possessor:
        out.append(replace(phrase, definite=not phrase.definite))
    out += [replace(phrase, adjective=a) for a in (None, *vocabulary['adjectives']) if a != phrase.adjective]
    out += [replace(phrase, count=c, plural=bool(c) or phrase.plural)
            for c in (None, *vocabulary['numerals']) if c != phrase.count]
    if phrase.possessor:
        out.append(replace(phrase, possessor=None))
        out += [replace(phrase, possessor=p) for p in phrase_variants(phrase.possessor, vocabulary['animate'], vocabulary)
                if is_simple(p)]
    if phrase.relative:
        relative = phrase.relative
        out.append(replace(phrase, relative=None))
        out += [replace(phrase, relative=replace(relative, **change)) for change in (
            *({'head_role': r} for r in ('subject', 'object') if r != relative.head_role),
            *({'tense': t} for t in ('past', 'present') if t != relative.tense),
            *({'verb': v} for v in vocabulary['transitive'] if v != relative.verb),
            *({'other': o} for o in phrase_variants(relative.other, everything, vocabulary) if is_simple(o)))]
    return out


def clause_variants(clause, vocabulary):
    """Every clause one change away from this one."""
    everything = vocabulary['animate'] + vocabulary['things']
    verbs = vocabulary['transitive'] if clause.object else vocabulary['intransitive']
    out = [replace(clause, verb=v) for v in verbs if v != clause.verb]
    out += [replace(clause, tense=t) for t in ('past', 'present', 'future') if t != clause.tense]
    if not clause.question:
        out.append(replace(clause, negated=not clause.negated))
    if not clause.negated:
        out.append(replace(clause, question=not clause.question))
    out += [replace(clause, subject=p) for p in phrase_variants(clause.subject, vocabulary['animate'], vocabulary)]
    if clause.object:
        out += [replace(clause, object=p) for p in phrase_variants(clause.object, everything, vocabulary)]
        if clause.object.noun in vocabulary['animate'] and not clause.subject.relative:
            out.append(replace(clause, subject=clause.object, object=clause.subject))
    return out


def ambiguous(language, vocabulary, target, text):
    """Whether a clause one change away from the target (two in an abjad, which hides vowels) is written the same
    in some word order but means something else."""
    meaning, shown = english(target), written(language, text)
    variants = clause_variants(target, vocabulary)
    if language.script != 'latin':
        variants += [w for v in variants for w in clause_variants(v, vocabulary)]
    return any(english(v) != meaning and any(written(language, realize(language, v, o)[0]) == shown
                                             for o in orders(language, v)) for v in variants)


def writing_note(language):
    abjad = ABJADS[language.script]
    finals = ', '.join(f'{a} -> {b}' for a, b in abjad['finals'].items())
    return (f"{language.name} is written in {language.script.capitalize()} letters as an abjad: each consonant has one "
            'letter (' + ', '.join(f'{c} {l}' for c, l in abjad['letters'].items()) + '); vowels are not written; a word '
            f"that begins with a vowel starts with {abjad['carrier']}; words are separated by spaces"
            + (f'; at the end of a word {finals} take their final forms.' if finals else '.'))


def describe(language, slot, name, host):
    placement = language.placement(slot)
    if placement == 'reduplication':
        root = language.roots['dog']
        return f'by repeating the first consonants and vowel of the root ({root} -> {first_syllable(root) + root})'
    form = language.markers[name]
    return {'prefix': f'with the prefix {form}-', 'suffix': f'with the suffix -{form}',
            'before': f'with the word "{form}" before the {host}', 'after': f'with the word "{form}" after the {host}'}[placement]


def sketch(language):
    """A grammar description complete enough to determine every sentence."""
    roles = {'S': 'subject', 'O': 'object', 'V': 'verb'}
    markers = language.markers
    by_class = lambda name: ', '.join(f'class {c + 1} -{markers[f"{name}:{c}"]}' for c in range(language.classes))
    lines = [f'Grammar of {language.name}:']
    if language.free_order:
        lines.append('- Word order is free: subject, object and verb may come in any order.')
    else:
        lines.append(f"- Word order: {', '.join(roles[c] for c in language.order)}; without an object: "
                     f"{', '.join(roles[c] for c in language.order.replace('O', ''))}.")
    if language.classes > 1:
        lines.append('- Nouns belong to two classes: class 1 is people and animals, class 2 is things.'
                     if language.semantic_classes else
                     f"- Nouns belong to {language.classes} classes; the glossary gives each noun's class.")
    lines.append(f'- Adjectives come {language.adjective} the noun'
                 + ('.' if language.classes == 1 else f" and take a suffix for the noun's class: {by_class('adjective')}."))
    if plural_name(language, 0) == 'plural':
        lines.append(f"- Plural nouns are marked {describe(language, 'plural', 'plural', 'noun phrase')}.")
    else:
        lines.append('- Plural nouns are marked by class: ' + '; '.join(
            f"class {c + 1} {describe(language, 'plural', f'plural:{c}', 'noun phrase')}" for c in range(language.classes)) + '.')
    lines += [f'- Numbers come {language.numeral_position} the noun; a noun with a number '
              f"{'still takes' if language.numeral_plural else 'does not take'} plural marking.",
              f"- \"The\" is marked {describe(language, 'definite', 'definite', 'noun phrase')}; indefinite nouns and "
              'nouns that have a possessor are unmarked.']
    possession = {'genitive': f"the possessor takes the suffix -{markers.get('genitive')}",
                  'possessed': f"the possessed noun takes the suffix -{markers.get('possessed')}",
                  'word': f"the word \"{markers.get('possession')}\" stands between them"}[language.possession]
    lines.append(f"- A possessor (\"the king's dog\") comes {language.possessor_position} the possessed noun and keeps "
                 f'its own "the" marking; {possession}.')
    if language.case == 'accusative':
        lines.append(f"- The object is marked with the suffix -{markers['case']}.")
    elif language.case == 'ergative':
        lines.append(f"- The subject of a verb that has an object is marked with the suffix -{markers['case']}; "
                     'other subjects are unmarked.')
    lines += [f"- Past tense is marked {describe(language, 'tense', 'past', 'verb')}; future tense "
              f"{describe(language, 'tense', 'future', 'verb')}; the present is unmarked.",
              f"- Negation is marked {describe(language, 'negation', 'negation', 'verb')}."]
    if language.irregular:
        lines.append('- Irregular forms in the glossary replace the root together with its plural or past marking; '
                     'other affixes attach to them as usual.')
    if language.agreement == 'number':
        lines.append(f"- When the subject is plural, the verb takes the suffix -{markers['agreement']}.")
    elif language.agreement == 'class':
        lines.append(f"- The verb takes a suffix for its subject's class: {by_class('agreement')}.")
    lines.append(f"- Yes/no questions add the word \"{markers['question']}\" at the "
                 f"{'start' if language.question == 'initial' else 'end'} of the sentence.")
    if language.relative:
        lines.append('- Relative clauses ("the dog that saw a cat", "the cat that the dog saw") leave out the shared '
                     'noun, keep the usual word order, case marking and agreement, take the word '
                     f"\"{markers['relative']}\" at their {'start' if language.relativizer_position == 'before' else 'end'}, "
                     f'and come {language.relative_position} the noun phrase they describe.')
    lines += ['- Inside a noun phrase, from the noun outward: adjective, number, possessor; "the" words go outside '
              'all of these.',
              '- Affixes and marker words attach from the root outward in this order. Nouns: '
              + ', '.join(language.noun_slots) + (', then the possession suffix' if language.possession != 'word' else '')
              + '. Verbs: ' + ', '.join(language.verb_slots) + '.']
    rules = {'delete': 'a suffix starting with a vowel follows a vowel, the first vowel is dropped',
             'glide': 'a suffix starting with a vowel follows a vowel, y is inserted between them',
             'voice': 'a suffix starting with a vowel follows p, t or k, that consonant becomes b, d or g',
             'epenthesis': f'a suffix starting with a consonant follows a consonant, {language.epenthetic} is inserted'}
    changes = [f'- When {rules[rule]}.' for rule in language.sandhi.values() if rule]
    if changes:
        lines += changes + ['- These changes happen only before suffixes, never after prefixes.']
    if language.harmony:
        lines.append('- Vowel harmony (applied before the changes above): in affixes, A is a after a root whose last '
                     'vowel is a, o or u, and e after i or e; I is u or i the same way. Irregular forms count as roots.')
    return lines


def glossary(language, vocabulary):
    entries = []
    words = (*vocabulary['animate'], *vocabulary['things'], *vocabulary['transitive'], *vocabulary['intransitive'],
             *vocabulary['adjectives'], *(NUMERALS[n] for n in vocabulary['numerals']))
    for word in words:
        notes = [f'class {language.class_of[word] + 1}'] if (
            word in NOUNS and language.classes > 1 and not language.semantic_classes) else []
        notes += [f'{feature} {language.irregular[f"{word}:{feature}"]}' for feature in ('plural', 'past')
                  if f'{word}:{feature}' in language.irregular]
        entries.append(f'{word} = {language.roots[word]}' + (f" ({', '.join(notes)})" if notes else ''))
    return 'Glossary: ' + ', '.join(entries)


def draw(seed, direction=None, script='latin'):
    """The language, vocabulary, direction, target and its shown order a seed fixes."""
    rng = random.Random(seed)
    language = random_language(rng, script)
    vocabulary = random_vocabulary(rng)
    drawn = rng.choice(('to_language', 'to_english'))
    target = random_clause(rng, language, vocabulary)
    return rng, language, vocabulary, direction or drawn, target, shown_order(rng, language, target)


def choose_examples(rng, language, vocabulary, target, needed, mode):
    """(clause, shown order) pairs; in olympiad mode they cover every fact the target needs, or None. No example
    shows more than OVERLAP of those facts, so the answer must be assembled from several sentences."""
    examples, covered, limit = [], set(), int(OVERLAP * len(needed))
    while len(examples) < (3 if mode == 'grammar' else MIN_EXAMPLES) or (mode == 'olympiad' and not needed <= covered):
        if len(examples) == MAX_EXAMPLES:
            return None
        candidates = []
        for clause in (random_clause(rng, language, vocabulary) for _ in range(40)):
            order = shown_order(rng, language, clause)
            atoms = realize(language, clause, order)[1]
            if (english(clause) != english(target) and all(clause != e for e, _ in examples)
                    and len(atoms & needed) <= limit):
                candidates.append((len(atoms & (needed - covered)) if mode == 'olympiad' else 0, rng.random(),
                                   (clause, order), atoms))
        if not candidates:
            return None
        *_, best, atoms = max(candidates, key=lambda c: c[:2])
        examples.append(best)
        covered |= atoms
    return examples


def build_puzzle(seed, mode, direction=None, script='latin'):
    """One puzzle, or None when the target is ambiguous or no example set within the limits determines it."""
    try:
        rng, language, vocabulary, direction, target, target_order = draw(seed, direction, script)
    except Exhausted:
        return None
    abjad = script != 'latin'
    target_text, needed = realize(language, target, target_order)
    if direction == 'to_english' and ambiguous(language, vocabulary, target, target_text):
        return None
    examples = choose_examples(rng, language, vocabulary, target, needed, mode)
    if examples is None:
        return None
    rng.shuffle(examples)
    if mode == 'grammar':
        lines = [f'Below is a short grammar of {language.name}, an invented language, followed by a glossary and '
                 'example sentences.' + (' Forms in the grammar and glossary are in Latin transcription.' if abjad else ''),
                 '', *sketch(language), *([f'- Writing: {writing_note(language)}'] if abjad else []), '',
                 glossary(language, vocabulary), '']
    else:
        lines = [f'Here are sentences in {language.name}, an invented language, with their English translations'
                 + (' and a Latin transcription. ' + writing_note(language) if abjad else '.'), '']
    shown = lambda text: f'{written(language, text)} ({text})' if abjad else text
    lines += [f'{i}. {shown(realize(language, c, o)[0])} = {english(c)}' for i, (c, o) in enumerate(examples, 1)]
    if direction == 'to_language':
        answers = sorted({written(language, realize(language, target, o)[0]) for o in orders(language, target)})
        source, goal = english(target), language.name + (f' in its {script.capitalize()} letters' if abjad else '')
    else:
        answers, source, goal = [english(target)], written(language, target_text), 'English'
    lines += ['', f'Translate into {goal}: {source}', '',
              'Work it out step by step, then give only the translation inside <answer></answer>.']
    typology = {k: v for k, v in asdict(language).items()
                if k not in ('name', 'roots', 'markers', 'class_of', 'irregular', 'script')}
    typology['irregular_forms'] = len(language.irregular)
    split_key = ('free' if language.free_order else language.order, language.case)
    key = f'{seed}:{mode}:{direction}' + (f':{script}' if abjad else '')
    return {'id': hashlib.sha256(key.encode()).hexdigest()[:16], 'seed': seed, 'mode': mode, **({'script': script} if abjad else {}),
            'direction': direction, 'split': 'test' if split_key in HELD_OUT else 'train', 'typology': typology,
            'target_features': {'possessor': any(p and p.possessor for p in (target.subject, target.object)),
                                'numeral': any(p and p.count for p in (target.subject, target.object)),
                                'relative': bool(target.subject.relative), 'question': target.question},
            'examples': len(examples), 'prompt': '\n'.join(lines),
            'answer': written(language, target_text) if direction == 'to_language' else answers[0], 'answers': answers}


def normalize(text):
    text = unicodedata.normalize('NFKC', text).translate(APOSTROPHES).translate(SCRIPT_FOLD)
    text = ''.join(c for c in text if unicodedata.category(c) not in ('Mn', 'Cf'))  # vowel points, direction marks
    return ' '.join(re.sub(r"[^\w\s']", ' ', text.lower()).split())


def check(puzzle, response):
    """True when the last <answer> in the response matches an accepted answer, ignoring case and punctuation."""
    found = ANSWER.findall(response)
    return bool(found) and normalize(found[-1]) in {normalize(a) for a in puzzle['answers']}


def script_for(seed, script):
    return ('hebrew', 'arabic')[seed // 2 % 2] if script == 'abjad' else script


def puzzles(start, count, mode, script='latin'):
    """Yield built puzzles, and None for each seed that gave none."""
    seed = start
    while count:
        puzzle = build_puzzle(seed, mode if mode != 'both' else ('olympiad', 'grammar')[seed % 2],
                              script=script_for(seed, script))
        seed += 1
        if puzzle:
            count -= 1
        yield puzzle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sample = sub.add_parser('sample')
    sample.add_argument('--script', choices=('latin', 'abjad', *ABJADS), default='latin')
    sample.add_argument('--seed', type=int, default=1)
    sample.add_argument('--mode', choices=('olympiad', 'grammar'), default='olympiad')
    sample.add_argument('--direction', choices=('to_language', 'to_english'))
    build = sub.add_parser('build')
    build.add_argument('--script', choices=('latin', 'abjad', *ABJADS), default='latin')
    build.add_argument('--count', type=int, default=1000)
    build.add_argument('--start', type=int, default=0)
    build.add_argument('--mode', choices=('olympiad', 'grammar', 'both'), default='both')
    build.add_argument('--out', type=Path, required=True)
    selftest = sub.add_parser('selftest')
    selftest.add_argument('--script', choices=('latin', 'abjad', *ABJADS), default='latin')
    selftest.add_argument('--count', type=int, default=40)
    args = parser.parse_args()

    if args.command == 'sample':
        puzzle = build_puzzle(args.seed, args.mode, args.direction, script_for(args.seed, args.script))
        if puzzle is None:
            raise SystemExit('This seed gives no puzzle (ambiguous target or no determining examples); try another.')
        print(puzzle['prompt'], '\n\nANSWERS:', puzzle['answers'], '\nTYPOLOGY:', json.dumps(puzzle['typology']))
    elif args.command == 'build':
        started, built, skipped = time.time(), [], 0
        for puzzle in puzzles(args.start, args.count, args.mode, args.script):
            if puzzle is None:
                skipped += 1
            else:
                built.append(puzzle)
        args.out.write_text(''.join(json.dumps(p) + '\n' for p in built), encoding='utf-8')
        count = lambda key: {v: sum(p[key] == v for p in built) for v in sorted({p[key] for p in built})}
        share = lambda test: round(sum(map(test, built)) / len(built), 3)
        olympiad = [p['examples'] for p in built if p['mode'] == 'olympiad']
        print(json.dumps({
            'built': len(built), 'skipped_seeds': skipped,
            'distinct_typologies': len({json.dumps(p['typology'], sort_keys=True) for p in built}),
            'split': count('split'), 'mode': count('mode'), 'direction': count('direction'),
            'languages_with': {'noun classes': share(lambda p: p['typology']['classes'] > 1),
                               'irregular forms': share(lambda p: p['typology']['irregular_forms'] > 0),
                               'free order': share(lambda p: p['typology']['free_order']),
                               'relative clauses': share(lambda p: p['typology']['relative']),
                               'a sound change': share(lambda p: any(p['typology']['sandhi'].values()))},
            'targets_with': {f: share(lambda p, f=f: p['target_features'][f]) for f in ('possessor', 'numeral', 'relative', 'question')},
            'olympiad_examples_median': statistics.median(olympiad) if olympiad else None,
            'olympiad_examples_max': max(olympiad) if olympiad else None,
            'prompt_words_median': statistics.median(len(p['prompt'].split()) for p in built),
            'seconds': round(time.time() - started, 1)}, indent=2))
    else:
        results = {'deterministic': True, 'check_accepts_answers': True, 'check_rejects_wrong': True,
                   'olympiad_examples_cover_answer': True, 'to_english_checked': 0, 'random_collisions': 0}
        sample_puzzles = [p for p in puzzles(10_000, args.count, 'both', args.script) if p]
        for p in sample_puzzles:
            script = p.get('script', 'latin')
            results['deterministic'] &= build_puzzle(p['seed'], p['mode'], script=script) == p
            if p['mode'] == 'olympiad':
                rng, language, vocabulary, _, target, order = draw(p['seed'], script=script)
                needed = realize(language, target, order)[1]
                shown = choose_examples(rng, language, vocabulary, target, needed, 'olympiad')
                results['olympiad_examples_cover_answer'] &= needed <= set().union(*(realize(language, *e)[1] for e in shown))
            results['check_accepts_answers'] &= all(check(p, f'steps...\n<answer>{a.upper()}!</answer>') for a in p['answers'])
            results['check_rejects_wrong'] &= not check(p, f"<answer>{p['answer']} x</answer>")
            if p['direction'] == 'to_english':
                rng, language, vocabulary, _, target, order = draw(p['seed'], script=script)
                text, meaning = written(language, realize(language, target, order)[0]), english(target)
                results['to_english_checked'] += 1
                for _ in range(3000):
                    other = random_clause(rng, language, vocabulary)
                    if english(other) != meaning and any(written(language, realize(language, other, o)[0]) == text
                                                         for o in orders(language, other)):
                        results['random_collisions'] += 1
                        break
        print(json.dumps({'puzzles': len(sample_puzzles), **results}, indent=2))


if __name__ == '__main__':
    main()
