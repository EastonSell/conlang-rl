"""The printed key is enough to write every sentence.

`scribe` is a second writer that knows nothing but the text of the key and the glossary, as a model would. Where it disagrees with the
generator, a puzzle has asked for something its prompt does not explain.
"""
import re
import unicodedata

import pytest

from conlang_rl import conlang_gen2 as gen
from conlang_rl.writing import class_of, key_label, world

VOWEL = re.compile('^[aeiouyæøœɐɑɒɔəɘɛɜɞɤɨɪɯɵɶʉʊʌʏ]')


def pairs(text):
    """'𐤀 b, 𐤁 k' -> [(sign, sound)]"""
    return [tuple(item.rsplit(' ', 1)) for item in text.split(', ') if ' ' in item]


def after(key, start, end='.'):
    """What the key lists after some words, up to the end of that sentence."""
    if start not in key:
        return ''
    return key.split(start, 1)[1].split(end + ' ', 1)[0].rstrip(end)


def sounds_first(text):
    return {sound: sign for sign, sound in pairs(text)}


class Scribe:
    def __init__(self, key, glossary):
        self.key = key
        self.tones = 'Tones are written' in key
        self.words = {}
        for entry in re.split(r', (?=[^()]* = )', glossary.removeprefix('Glossary: ')):
            name, form = entry.split(' = ', 1)
            self.words[name] = form.split(' (')[0].split(' ', 1)
        divider = re.search(r'Words are separated by (\S)', key)
        self.divider = '' if 'no spaces between words' in key else divider[1] if divider else ' '
        self.letters = sounds_first(after(key, 'Each sound has a letter: ') or after(key, 'Consonants have letters: ') or after(key, 'unless something else is written: ')
                                    or after(key, 'Consonants: '))
        self.finals = dict(re.findall(r'(\S) becomes (\S)', after(key, 'At the end of a word ')))

    def tone(self, tone):
        return tone if self.tones else ''

    def write(self, words):
        return self.divider.join(self.word(w) for w in words)

    def word(self, word):
        """A word given as its parts: [(label, [(sound, tone)], kind)], lemma, category, whether the root changed, whether it is plural."""
        parts, lemma, category, changed, plural = word
        if 'is one sign, whatever its sound' in self.key:
            return self.meanings(parts, lemma)
        silent = 'silent sign for its kind of meaning' in self.key
        glyphs = 'sound glyphs in small letters' in self.key
        signs = 'word sign in the glossary' in self.key or 'word glyph in the glossary' in self.key
        everything = [s for _, sounds, _ in parts for s in sounds]
        roots = [i for i, part in enumerate(parts) if part[2] == 'root']
        if not (silent or glyphs or signs) or not roots:
            return self.sounds(everything)
        first, last = roots[0], roots[-1]
        before, core, behind = ([s for _, sounds, _ in parts[a:b] for s in sounds] for a, b in ((0, first), (first, last + 1), (last + 1, None)))
        sign = self.words[lemma][1] if lemma in self.words and len(self.words[lemma]) > 1 else None
        out = [self.sounds(before)] if before else []
        near = self.last_vowel(before) or (None if self.last_vowel(core) else next((s for s, _ in behind if VOWEL.match(s)), None))
        single = first == last and not changed
        if glyphs:
            has_sign = sign and any(c.isupper() for c in sign)
            if single and has_sign:
                big = '-'.join(piece for piece in sign.split('-') if piece.isupper() or piece == piece.upper())
                out.append(big)
                if 'is followed by the sound glyph for that consonant' in self.key and not behind and not VOWEL.match(core[-1][0]):
                    out.append(self.sounds(core[-1:], self.last_vowel(core)))
            else:
                out.append(self.sounds(core, near))
            if behind:
                out.append(self.sounds(behind, self.last_vowel(before + core)))
            return '-'.join(out)
        mark = re.search(r'the sign is followed by (\S)\.', self.key)
        listed = re.search(r'right (?:before|after) its root: (.*?)\.(?: |$)', self.key)
        kinds = {kind: sign for sign, names in (item.split(' ', 1) for item in listed[1].split(', ')) for kind in names.split(' or ')} if listed else {}
        by_sound = True
        if single and sign:  # the glossary gives a word by itself: spelled by sound there, it has no sign of its own
            try:
                alone = self.sounds(core)
                by_sound = any(same(sign, form) for form in [alone, *(k + alone for k in kinds.values()), *(alone + k for k in kinds.values())])
            except (KeyError, StopIteration):
                by_sound = False  # the key leaves out sounds that only a word with its own sign has
        if single and sign and not by_sound:
            out.append(sign)  # the glossary's form already has the stroke that follows a word sign
            assert not mark or sign.endswith(mark[1])
        else:
            kind, spelled = class_of(lemma, category), self.sounds(core, near)
            if kind in kinds:
                out += [kinds[kind], spelled] if 'right before its root' in self.key else [spelled, kinds[kind]]
            else:
                out.append(spelled)
        if behind:
            out.append(self.sounds(behind, self.last_vowel(before + core)))
        strokes = re.search(r'marked as plural ends with the silent sign (\S)\.', self.key)
        return ''.join(out) + (strokes[1] if strokes and plural else '')

    def meanings(self, parts, lemma):
        signs = {label: sign for sign, label in (item.split(' ', 1) for item in after(self.key, 'Signs for grammatical parts: ').split(', ') if ' ' in item)}
        out, seen = '', None
        for label, _, kind in parts:
            if kind == 'root' and seen == label:
                continue
            name = gen.english_number(int(label[1:])) if label.startswith('#') else label
            out += self.words[lemma][1] if kind == 'copy' else self.words[name][1] if kind == 'root' else signs[key_label(label)]
            seen = label
        return out

    def last_vowel(self, segments):
        return next((s for s, _ in reversed(segments) if VOWEL.match(s)), None)

    def sounds(self, segments, echo=None):
        key = self.key
        for words, method in (('Each sound has a letter', self.alphabet), ('Consonants have letters', self.abjad), ('each read with the vowel', self.abugida),
                              ('Each sign is a syllable', self.syllables), ('one block', self.blocks), ('sound glyphs in small letters', self.glyphs)):
            if words in key:
                return method(segments, echo)
        raise AssertionError(f'no way of writing in: {key}')

    def finish(self, text):
        return text[:-1] + self.finals.get(text[-1], text[-1])

    def alphabet(self, segments, echo):
        return self.finish(''.join(self.letters[s] + self.tone(t) for s, t in segments))

    def abjad(self, segments, echo):
        long = {item.split(' ')[1]: item.split(' ')[0] for item in after(self.key, 'Only long vowels are written inside a word: ').split(', ') if ' ' in item}
        carrier = re.search(r'begins with a vowel starts with (\S+)\.', self.key)
        out = []
        for i, (s, _) in enumerate(segments):
            if s in self.letters:
                out.append(self.letters[s])
                continue
            if i == 0:
                out.append(carrier[1])
            if s in long and not (i == 0 and long[s] == carrier[1]):
                out.append(long[s])
        double = {pair: sign for sign, pair in pairs(after(self.key, 'two consonants in a row: '))}
        text, i = '', 0
        while i < len(out):
            if ''.join(out[i:i + 2]) in double and i + 1 < len(out):
                text, i = text + double[''.join(out[i:i + 2])], i + 2
            else:
                text, i = text + out[i], i + 1
        return self.finish(text)

    def abugida(self, segments, echo):
        inherent = re.search(r'each read with the vowel (\S+) unless', self.key)[1]
        signs = {sound: sign for sign, sound in pairs(after(self.key, 'Signs that replace that vowel: '))}
        killer = re.search(r'no vowel after it takes (\S+)\.', self.key)
        alone = sounds_first(after(self.key, 'Vowels with no consonant before them: '))
        out, i = '', 0
        while i < len(segments):
            s, t = segments[i]
            follows = segments[i + 1] if i + 1 < len(segments) else (None, '')
            if s not in self.letters:
                out += alone[s] + self.tone(t)
            elif follows[0] is None or follows[0] in self.letters:
                out += killer[1].replace('◌', self.letters[s])
            else:
                out += (self.letters[s] if follows[0] == inherent else signs[follows[0]].replace('◌', self.letters[s])) + self.tone(follows[1])
                i += 1
            i += 1
        return out

    def syllables(self, segments, echo):
        cells = {sound: sign for sign, sound in pairs(after(self.key, 'Each sign is a syllable: '))}
        closed = {sound: sign for sign, sound in pairs(after(self.key, '(la + am for lam): '))}
        alone = {sound: sign for sign, sound in pairs(after(self.key, 'Sign for a consonant alone: '))}
        bare = {sound: sign for sign, sound in pairs(after(self.key, 'is written with these signs: '))}
        out, i, previous = '', 0, echo
        while i < len(segments):
            s, t = segments[i]
            follows = segments[i + 1] if i + 1 < len(segments) else ('', '')
            if VOWEL.match(s):
                out, previous = out + cells[s] + self.tone(t), s
            elif VOWEL.match(follows[0]):
                out, previous, i = out + cells[s + follows[0]] + self.tone(follows[1]), follows[0], i + 1
            elif s in alone:
                out += alone[s]
            elif previous and previous + s in closed:
                out += closed[previous + s]
            elif 'with no vowel after it is not written' in self.key:
                pass
            elif s in bare:
                out += bare[s]
            else:
                out += cells[s + (previous or next(x for x, _ in segments[i:] if VOWEL.match(x)))]
            i += 1
        return out

    def blocks(self, segments, echo):
        vowels = sounds_first(after(self.key, 'Vowels: '))
        out, i = '', 0
        start, middle, end = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ', 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ', ' ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ'
        while i < len(segments):
            a, v, z, tone = 'ㅇ', 'ㅡ', ' ', ''
            if segments[i][0] in self.letters:
                a, i = self.letters[segments[i][0]], i + 1
            if i < len(segments) and segments[i][0] in vowels:
                v, tone, i = vowels[segments[i][0]], self.tone(segments[i][1]), i + 1
                if i < len(segments) and segments[i][0] in self.letters and (i + 1 == len(segments) or segments[i + 1][0] in self.letters):
                    z, i = self.letters[segments[i][0]], i + 1
            out += chr(0xAC00 + (start.index(a) * 21 + middle.index(v)) * 28 + end.index(z)) + tone
        return out

    def glyphs(self, segments, echo):
        letters = sounds_first(after(self.key, 'Letters: '))

        def toned(s, t):
            return letters[s][0] + self.tone(t) + letters[s][1:] if self.tone(t) else letters[s]
        out, i, previous = [], 0, echo
        while i < len(segments):
            s, t = segments[i]
            follows = segments[i + 1] if i + 1 < len(segments) else ('', '')
            if VOWEL.match(s):
                out, previous = [*out, toned(s, t)], s
            elif VOWEL.match(follows[0]):
                out, previous, i = [*out, letters[s] + toned(*follows)], follows[0], i + 1
            else:
                out.append(letters[s] + letters[previous or next(x for x, _ in segments[i:] if VOWEL.match(x))])
            i += 1
        return '-'.join(out)


def take_apart(word):
    return [(label, list(sounds), kind) for label, sounds, kind in word.morphs], word.lemma, word.category, word.changed, word.plural


def same(one, other):
    return unicodedata.normalize('NFC', one) == unicodedata.normalize('NFC', other)


def disagreements(script, seeds):
    found, tried = [], 0
    for seed in seeds:
        try:
            language = gen.random_language(seed, script=script)
        except gen.Exhausted:
            continue
        rng, used, sentences = gen.pick(seed, 'scribe'), {}, []
        for _ in range(8):
            clause = gen.random_clause(rng, language)
            words = gen.realize(language, clause)[0]
            sentences.append((clause, words, language.writing.join(words, used)))
        listed = gen.glossary(language, gen.glossary_lemmas(language), used)
        scribe = Scribe(' '.join(language.writing.key(used)), listed)
        for clause, words, text in sentences:
            tried += 1
            try:
                mine = scribe.write([take_apart(w) for w in words])
            except (KeyError, StopIteration, TypeError, RuntimeError) as error:
                mine = f'{type(error).__name__}: {error}'
            if not same(mine, text):
                found.append((seed, gen.english(clause), gen.speak(language, words), text, mine))
    return tried, found


@pytest.mark.parametrize('script', [s for s in world()['scripts'] if s != 'latin'])
def test_the_key_is_enough(script):
    tried, found = disagreements(script, range(70_000_000, 70_000_012))
    assert tried > 30
    assert not found, f'{len(found)} of {tried}: {found[0]}'
