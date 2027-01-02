"""Ninety writing systems for invented languages.

A language's words are strings of sounds. An Orthography writes them in one script and can print the key a reader needs:
alphabets; abjads (consonants only); abugidas such as Brahmi (a letter carries a vowel); syllabaries such as Linear B;
Hangul blocks; hieroglyphs and cuneiform (sound signs, word signs and silent signs that class a word's meaning);
Chinese-style signs for whole morphemes; Maya in the letters scholars use for it, since Unicode has no Maya glyphs yet;
and scripts nobody can read, or that never existed.

Each sound gets the script's nearest free letter. Sounds left over get the nearest letter with an extra mark, as real
spelling systems do. The key in the puzzle is always the authority, whatever the sign stood for historically.
"""
from __future__ import annotations

from functools import lru_cache
import gzip
import json
from pathlib import Path
import unicodedata

SYLLABIC, SONORANT, NASAL, LABIAL, HIGH, LOW, FRONT = 2, 6, 12, 14, 22, 23, 24  # places in PHOIBLE's feature strings
TONES = {'high': '\u0301', 'low': '\u0300', 'mid': '\u0304', 'falling': '\u0302', 'rising': '\u030c'}
MARKS = ('\u0307', '\u0323', '\u0308', '\u0331')  # for consonants without a letter of their own
VOWEL_MARKS = ('\u0306', '\u030a', '\u0325', '\u032d')
# characters for grammatical parts with no character of their own: calendar signs, classical particles, hexagram names
SPARE_HAN = ('甲乙丙丁戊庚辛壬癸丑寅卯辰巳午未申酉戌亥乃乎者也焉哉兮矣耶爾而則若夫蓋凡惟雖且亦既已曾每各諸所厥非勿莫弗毋微靡無有云曰'
             '乾坤屯蒙需訟比畜履泰否同謙豫隨蠱臨觀噬賁剝復妄頤坎離咸恆遯晉夷睽蹇損益夬姤萃困革鼎震艮漸歸豐巽兌渙節孚濟')
JAMO_START = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ'
JAMO_VOWEL = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ'
JAMO_END = ' ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ'
# noun categories -> the class signs of hieroglyphs and cuneiform
CLASS_OF = {'animal': 'animal', 'bird': 'bird', 'plant': 'plant', 'food': 'food', 'body': 'body', 'tool': 'wood', 'weapon': 'metal',
            'vessel': 'vessel', 'clothing': 'cloth', 'furniture': 'wood', 'building': 'building', 'structure': 'building',
            'vehicle': 'boat', 'writing': 'writing', 'idea': 'writing', 'event': 'writing', 'landform': 'hills', 'water': 'water',
            'sky': 'star', 'group': 'town', 'art': 'wood'}
WOMEN = set('woman wife mother girl daughter sister queen princess nun witch aunt widow'.split())
CHILDREN = set('child boy baby son orphan twin teenager'.split())
RULERS = set('king emperor prince chief governor'.split())
TREES = set('tree oak pine willow palm branch'.split())


@lru_cache(maxsize=None)
def world():
    with gzip.open(Path(__file__).parent / 'data' / 'world.json.gz') as f:
        return json.load(f)


def has(sound, feature):
    return world()['features'].get(sound, '0' * 40)[feature] == '+'


@lru_cache(maxsize=None)
def distance(a, b):
    """How unlike two sounds are: the features on which PHOIBLE describes them differently."""
    if a == b:
        return 0
    x, y = world()['features'].get(a), world()['features'].get(b)
    if x is None or y is None:
        return 99
    return 1 + sum(p != q for p, q in zip(x, y))


def assign(sounds, letters, marks, limit=9):
    """Give each sound a sign: the nearest free letter first, then letters without a sound, then a marked letter."""
    signs, free = {}, {sign: value for sign, value in letters}
    close = sorted((distance(sound, value), i, j, sound, sign) for i, sound in enumerate(sounds)
                   for j, (sign, value) in enumerate(letters) if value)
    for gap, _, _, sound, sign in close:
        if gap <= limit and sound not in signs and sign in free:
            signs[sound] = sign
            del free[sign]
    spare = [sign for sign, value in letters if value is None and sign in free]
    taken = {unicodedata.normalize('NFC', sign) for sign in signs.values()}
    for sound in sounds:
        if sound in signs:
            continue
        if spare:
            signs[sound] = spare.pop(0)
        else:
            closest = sorted(letters, key=NearTo(sound))
            options = [sign + mark for mark in marks for sign, _ in closest[:3]] + [sign + mark for sign, _ in closest for mark in marks]
            signs[sound] = next(s for s in options if unicodedata.normalize('NFC', s) not in taken)
        taken.add(unicodedata.normalize('NFC', signs[sound]))
    return signs


class NearTo:
    """A sorting key: letters nearest to a sound come first."""

    def __init__(self, sound):
        self.sound = sound

    def __call__(self, letter):
        return distance(self.sound, letter[1]) if letter[1] else 99


def with_tone(symbol, tone):
    """A vowel with its tone mark on the letter itself: aː + high -> áː."""
    return symbol[0] + tone + symbol[1:] if tone else symbol


def ipa(segments):
    return ''.join(with_tone(symbol, tone) for symbol, tone in segments)


def fits(name, consonants, vowels):
    """Whether a script has room for a language's sounds."""
    system = world()['scripts'][name]
    if system['type'] == 'hangul':
        return len(consonants) <= 15 and len(vowels) <= 15
    if 'pool' in system and system['type'] == 'syllabary':
        return (len(consonants) + 1) * len(vowels) <= len(system['pool'])
    return True


def class_of(lemma, category):
    """The meaning class that a silent sign shows for a word."""
    if category == 'person':
        return ('woman' if lemma in WOMEN else 'child' if lemma in CHILDREN else 'ruler' if lemma in RULERS else 'man')
    if category == 'plant':
        return 'tree' if lemma in TREES else 'plant'
    if category == 'verb':
        verbs = {'motion': '''follow chase bring move run walk dance jump travel crawl march wander return leave arrive climb fly swim
                     skate hurry visit send dive nod bow kneel''', 'sight': 'see watch notice examine recognize read cry sleep',
                 'speech and feeling': '''eat cook taste swallow chew call thank greet teach love hate fear admire praise want mention
                     describe explain talk shout whisper sing laugh smile speak complain argue ask forget remember'''}
        for kind, words in verbs.items():
            if lemma in words.split():
                return kind
        return 'force'
    if category == 'adjective':
        return 'quality'
    return CLASS_OF.get(category)


class Word:
    """One word: its morphemes in order, each [label, sounds, kind], kind being root, affix or copy."""

    def __init__(self, lemma, category, label, segments):
        self.lemma, self.category = lemma, category
        self.morphs = [[label, list(segments), 'root' if lemma else 'affix']]  # a grammar word such as "the" has no root
        self.changed = False  # the root's own sounds were altered
        self.plural = False
        self.written = None  # its spelling, where the same finished word is compared many times

    def segments(self):
        return [segment for _, sounds, _ in self.morphs for segment in sounds]

    def segments_of_root(self):
        return [segment for _, sounds, kind in self.morphs if kind == 'root' for segment in sounds]


class Orthography:
    def __init__(self, name, rng, consonants, vowels, tones, loss=True):
        system = world()['scripts'][name]
        self.name, self.system, self.type = name, system, system['type']
        self.vowels = list(vowels)
        self.consonants = list(consonants)
        self.tonal = bool(tones)
        self.writes_tone = bool(tones) and (self.type in ('alphabet', 'maya') or rng.random() < 0.6)
        self.divider = system.get('divider', ' ')
        self.logograms, self.pool = {}, []
        self.complement = rng.random() < 0.5
        self.long_written = False
        getattr(self, 'set_up_' + self.type)(rng, loss)
        if system.get('logograms') == 'han':
            self.logograms = world()['words']['han']
        elif 'logograms' in system:
            self.logograms = system['logograms']

    # setting up each kind of script

    def letters(self, rng):
        letters = self.system['letters']
        if self.system.get('invented'):
            letters = rng.sample(letters, len(letters))
        return letters

    def set_up_alphabet(self, rng, loss):
        letters = self.letters(rng)
        vowels = [x for x in letters if x[1] and has(x[1], SYLLABIC)]
        others = [x for x in letters if not (x[1] and has(x[1], SYLLABIC))]
        valued = [x for x in others if x[1]]
        spare = [x for x in others if not x[1]]
        cut = len(spare) * len(self.vowels) // (len(self.vowels) + len(self.consonants)) + 1
        self.signs = {**assign(self.vowels, vowels + spare[:cut] or valued, VOWEL_MARKS), **assign(self.consonants, valued + spare[cut:], MARKS)}

    def set_up_abjad(self, rng, loss):
        letters = self.letters(rng)
        self.carrier = next((sign for sign, value in letters if value == 'ʔ'), letters[0][0])
        usable = letters if 'ʔ' in self.consonants else [x for x in letters if x[0] != self.carrier]
        self.signs = assign(self.consonants, usable, MARKS)
        long = [v for v in self.vowels if 'ː' in v]
        self.long_written = bool(long) and self.name != 'hieroglyphs' and rng.random() < 0.5
        by_sound = {value: sign for sign, value in letters}
        self.long_signs = {}
        for vowel in long if self.long_written else []:
            kind = 'j' if has(vowel, FRONT) else 'ʔ' if has(vowel, LOW) else 'w'
            self.long_signs[vowel] = by_sound.get(kind, self.carrier)
        self.pairs = {}
        for sign, first, second in self.system.get('pairs', []):
            first, second = by_sound.get(first), by_sound.get(second)
            self.pairs[(first, second)] = sign

    def set_up_abugida(self, rng, loss):
        self.signs = assign(self.consonants, self.letters(rng), MARKS)
        self.inherent = nearest('a', self.vowels)
        others = [v for v in self.vowels if v != self.inherent]
        self.vowel_signs = {self.inherent: '', **assign(others, self.system['vowels'], VOWEL_MARKS)}
        value_of = {sign: value for sign, value in self.system['vowels']}
        standing = {value: sign for sign, value in self.system['standing'] if value}
        base = self.system.get('carrier') or standing['a']
        self.standing = {self.inherent: base}
        for vowel in others:
            sign = self.vowel_signs[vowel]
            self.standing[vowel] = standing.get(value_of.get(sign)) or self.place_vowel(base, sign)

    def place_vowel(self, letter, sign):
        return sign + letter if sign and sign[0] in self.system.get('left', []) else letter + sign

    def set_up_syllabary(self, rng, loss):
        system = self.system
        self.invented_grid = {}
        if 'pool' in system:
            pool = rng.sample(system['pool'], len(system['pool']))
            for i, consonant in enumerate([''] + self.consonants):
                for j, vowel in enumerate(self.vowels):
                    self.invented_grid[(consonant, vowel)] = pool[i * len(self.vowels) + j]
            self.bare = 'echo'
            return
        self.grid = {(onset, vowel): sign for sign, onset, vowel in system['cells']}
        rows = list(dict.fromkeys(onset for _, onset, _ in system['cells'] if onset))
        columns = [v for v in dict.fromkeys(vowel for _, _, vowel in system['cells']) if ('', v) in self.grid]
        self.row_of = self.split_marks(assign(self.consonants, [[r, r] for r in rows], MARKS), MARKS)
        self.column_of = self.split_marks(assign(self.vowels, [[c, c] for c in columns], VOWEL_MARKS), VOWEL_MARKS)
        self.closed = {(vowel, coda): sign for sign, vowel, coda in system.get('closed', [])}
        self.bare = system['bare'] if loss or system['bare'] != 'drop' else 'echo'
        if self.bare not in ('echo', 'drop'):
            self.bare = nearest(self.bare, columns)
            self.bare_column = self.bare
        self.final = {}
        if 'final' in system:
            sign, sound = system['final']
            for consonant, (row, mark) in self.row_of.items():
                if row == sound and not mark:
                    self.final[consonant] = sign

    def split_marks(self, signs, marks):
        return {sound: ((sign[:-1], sign[-1]) if sign[-1] in marks else (sign, '')) for sound, sign in signs.items()}

    def set_up_hangul(self, rng, loss):
        letters = [x for x in self.system['letters'] if x[0] != 'ㅇ']
        self.signs = assign(self.consonants, letters, MARKS, limit=99)  # a block has no room for marks
        self.vowel_signs = assign(self.vowels, [x for x in self.system['vowels'] if x[0] != 'ㅡ'], VOWEL_MARKS, limit=99)

    def set_up_morphemes(self, rng, loss):
        if 'pool' in self.system:
            self.pool = rng.sample(self.system['pool'], len(self.system['pool']))
        else:
            words = world()['words']
            taken = set(words['han'].values()) | set(words['han_grammar'].values()) | set(words['han_numbers'])
            self.pool = [c for c in SPARE_HAN if c not in taken]
        self.sign_of = {}

    def set_up_maya(self, rng, loss):
        letters = [x for x in world()['scripts']['latin']['letters'] if x[0] not in 'ħıɣʋɓɗŋ']
        vowels = [x for x in letters if x[1] and has(x[1], SYLLABIC)]
        self.signs = {**assign(self.vowels, vowels, VOWEL_MARKS), **assign(self.consonants, [x for x in letters if x not in vowels], MARKS)}
        self.word_share = 0.6

    # writing

    def spell(self, word, used=None):
        """Write one word. `used`, if given, collects the signs for the key: {kind: {sign: meaning}}."""
        used = {} if used is None else used
        if self.type == 'morphemes':
            return self.spell_morphemes(word, used)
        classes = self.system.get('classes', {})
        if not self.logograms and not classes and self.type != 'maya':
            return self.sounds(word.segments(), used)
        roots = [i for i, m in enumerate(word.morphs) if m[2] == 'root']
        if not roots:
            return self.sounds(word.segments(), used)
        first, last = roots[0], roots[-1]
        before = [s for m in word.morphs[:first] for s in m[1]]
        core = [s for m in word.morphs[first:last + 1] for s in m[1]]
        after = [s for m in word.morphs[last + 1:] for s in m[1]]
        plain = not word.changed and first == last
        parts = [self.sounds(before, used)] if before else []
        sign = self.word_sign(word) if plain else None
        if sign:
            used.setdefault('words', {})[sign] = word.lemma
            parts.append(sign)
            if self.type == 'maya' and self.complement and core[-1][0] in self.consonants and not after:
                parts.append(self.sounds([core[-1]], used, echo=self.last_vowel(core)))
            if self.system.get('word_sign'):
                parts.append(self.system['word_sign'])
        else:
            # a consonant without a vowel looks for one before it in the word, then after it, across the parts
            near = self.last_vowel(before) or (None if self.last_vowel(core) else next((s for s, _ in after if s in self.vowels), None))
            parts.append(self.sounds(core, used, echo=near))
            kind = class_of(word.lemma, word.category) if word.lemma else None
            if kind in classes:
                used.setdefault('classes', {})[classes[kind]] = kind
                parts.insert(len(parts) - 1 if self.system['place'] == 'before' else len(parts), classes[kind])
        if after:
            parts.append(self.sounds(after, used, echo=self.last_vowel(before + core)))
        if word.plural and 'plural' in self.system:
            used.setdefault('classes', {})[self.system['plural']] = 'plural'
            parts.append(self.system['plural'])
        return ('-' if self.type == 'maya' else '').join(parts)

    def word_sign(self, word):
        if self.type == 'maya':
            if word.lemma in self.logograms:
                return ''.join(self.signs[s] for s, _ in word.segments_of_root()).upper()
            return None
        return self.logograms.get(word.lemma)

    def last_vowel(self, segments):
        return next((s for s, _ in reversed(segments) if s in self.vowels), None)

    def spell_morphemes(self, word, used):
        out = []
        for label, _, kind in word.morphs:
            if kind == 'root' and out and label == out[-1][1]:
                continue  # the second half of a root split by an infix
            sign = self.morpheme_sign(word.lemma if kind == 'copy' else label)
            out.append((sign, label))
            used.setdefault({'root': 'words', 'copy': 'copies'}.get(kind, 'endings'), {})[sign] = label
        return ''.join(sign for sign, _ in out)

    def morpheme_sign(self, label):
        if label not in self.sign_of:
            han = self.system.get('logograms') == 'han'
            words = world()['words']
            number = label[1:] if label.startswith('#') else ''
            if han and label in words['han']:
                self.sign_of[label] = words['han'][label]
            elif han and label in words['han_grammar']:
                self.sign_of[label] = words['han_grammar'][label]
            elif han and number and int(number) <= 10:
                self.sign_of[label] = words['han_numbers'][int(number) - 1]
            else:
                self.sign_of[label] = self.pool.pop(0)
        return self.sign_of[label]

    def sounds(self, segments, used, echo=None):
        return getattr(self, 'sounds_' + self.type)(segments, used, echo)

    def tone(self, tone):
        return tone if self.writes_tone else ''

    def note(self, used, kind, sign, sound):
        used.setdefault(kind, {})[sign] = sound
        return sign

    def finish(self, text):
        finals = self.system.get('finals', {})
        return text[:-1] + finals.get(text[-1], text[-1]) if text else text

    def sounds_alphabet(self, segments, used, echo):
        return self.finish(''.join(self.note(used, 'letters', self.signs[s], s) + self.tone(t) for s, t in segments))

    def sounds_abjad(self, segments, used, echo):
        letters = []
        for i, (sound, _) in enumerate(segments):
            if sound in self.signs:
                letters.append(self.note(used, 'letters', self.signs[sound], sound))
            else:
                if i == 0:
                    letters.append(self.note(used, 'carrier', self.carrier, 'a vowel at the start'))
                if sound in self.long_signs and not (i == 0 and self.long_signs[sound] == self.carrier):
                    self.note(used, 'long', self.long_signs[sound] + ' ' + sound, sound)
                    letters.append(self.long_signs[sound])
        out, i = [], 0
        while i < len(letters):
            pair = self.pairs.get(tuple(letters[i:i + 2]))
            if pair:
                self.note(used, 'pairs', pair, letters[i] + letters[i + 1])
                out.append(pair)
                i += 2
            else:
                out.append(letters[i])
                i += 1
        return self.finish(''.join(out))

    def sounds_abugida(self, segments, used, echo):
        out, i = [], 0
        while i < len(segments):
            sound, tone = segments[i]
            following = segments[i + 1] if i + 1 < len(segments) else (None, '')
            if sound in self.signs:
                letter = self.note(used, 'letters', self.signs[sound], sound)
                if following[0] in self.vowel_signs:
                    sign = self.vowel_signs[following[0]]
                    if sign:
                        self.note(used, 'vowels', sign, following[0])
                    out.append(self.place_vowel(letter, sign) + self.tone(following[1]))
                    i += 2
                    continue
                self.note(used, 'killer', self.system['killer'], 'no vowel')
                out.append(letter + self.system['killer'])
            else:
                out.append(self.note(used, 'standing', self.standing[sound], sound) + self.tone(tone))
            i += 1
        return ''.join(out)

    def cell(self, consonant, vowel, used):
        """The sign for a syllable; '' as consonant for a vowel alone."""
        if self.invented_grid:
            return self.note(used, 'syllables', self.invented_grid[(consonant, vowel)], consonant + vowel)
        row, mark = self.row_of[consonant] if consonant else ('', '')
        column, vowel_mark = self.column_of[vowel]
        if (row, column) in self.grid:
            return self.note(used, 'syllables', self.grid[(row, column)] + mark + vowel_mark, consonant + vowel)
        base = next(self.grid[(r, c)] for r, c in self.grid if r == row)
        alone = self.grid[('', column)] + vowel_mark
        return self.note(used, 'syllables', base + mark + alone, consonant + vowel)

    def sounds_syllabary(self, segments, used, echo):
        out, i, previous = [], 0, echo
        while i < len(segments):
            sound, tone = segments[i]
            following = segments[i + 1] if i + 1 < len(segments) else (None, '')
            if sound in self.vowels:
                out.append(self.cell('', sound, used) + self.tone(tone))
                previous = sound
            elif following[0] in self.vowels:
                out.append(self.cell(sound, following[0], used) + self.tone(following[1]))
                previous = following[0]
                i += 1
            else:
                out.append(self.bare_consonant(sound, previous, segments[i + 1:], used))
            i += 1
        return ''.join(out)

    def bare_consonant(self, sound, previous, rest, used):
        """A consonant with no vowel after it."""
        if not self.invented_grid:
            if sound in self.final:
                return self.note(used, 'final', self.final[sound], sound)
            row, mark = self.row_of[sound]
            if self.closed and previous:
                column, vowel_mark = self.column_of[previous]
                if (column, row) in self.closed and not mark and not vowel_mark:
                    return self.note(used, 'closed', self.closed[(column, row)], previous + sound)
            if self.bare == 'drop':
                return ''
            if self.bare != 'echo':
                sign = self.grid.get((row, self.bare_column))
                if sign:
                    return self.note(used, 'bare', sign + mark, sound)
        vowel = previous or next((s for s, _ in rest if s in self.vowels), self.vowels[0])
        return self.cell(sound, vowel, used)

    def sounds_hangul(self, segments, used, echo):
        out, i = [], 0
        while i < len(segments):
            start, vowel, tone, end = 'ㅇ', 'ㅡ', '', ' '
            if segments[i][0] in self.signs:
                start = self.note(used, 'letters', self.signs[segments[i][0]], segments[i][0])
                i += 1
            if i < len(segments) and segments[i][0] in self.vowel_signs:
                vowel = self.note(used, 'vowels', self.vowel_signs[segments[i][0]], segments[i][0])
                tone = self.tone(segments[i][1])
                i += 1
                alone = i < len(segments) and segments[i][0] in self.signs and (
                    i + 1 == len(segments) or segments[i + 1][0] in self.signs)
                if alone:
                    end = self.note(used, 'letters', self.signs[segments[i][0]], segments[i][0])
                    i += 1
            block = (JAMO_START.index(start) * 21 + JAMO_VOWEL.index(vowel)) * 28 + JAMO_END.index(end)
            out.append(chr(0xAC00 + block) + tone)
        return ''.join(out)

    def sounds_maya(self, segments, used, echo):
        out, i, previous = [], 0, echo
        while i < len(segments):
            sound, tone = segments[i]
            following = segments[i + 1] if i + 1 < len(segments) else (None, '')
            sign = self.signs[sound]
            if sound in self.vowels:
                sign, previous = with_tone(sign, self.tone(tone)), sound
            elif following[0] in self.vowels:
                sign += with_tone(self.signs[following[0]], self.tone(following[1]))
                previous = following[0]
                i += 1
            else:
                vowel = previous or next((s for s, _ in segments[i + 1:] if s in self.vowels), self.vowels[0])
                sign += self.note(used, 'letters', self.signs[vowel], vowel)
            self.note(used, 'maya', sign, '')
            out.append(sign)
            i += 1
        for symbol in dict.fromkeys(s for s, _ in segments):
            self.note(used, 'letters', self.signs[symbol], symbol)
        return '-'.join(out)

    def join(self, words, used=None):
        return self.divider.join(self.spell(w, used) for w in words)

    # the key

    def key(self, used):
        """Lines that say how to read and write everything in `used`."""
        listed = {kind: ', '.join(f'{sign} {value}' for sign, value in sorted(signs.items(), key=second)) for kind, signs in used.items()}
        lines = getattr(self, 'key_' + self.type)(listed, used)
        if self.tonal:
            lines.append('Tones are written with the same accents as in the transcription.' if self.writes_tone and self.type != 'morphemes'
                         else 'Tones are not written.')
        if self.divider == '':
            lines.append('There are no spaces between words.')
        elif self.divider != ' ':
            lines.append(f'Words are separated by {self.divider}')
        return lines

    def key_alphabet(self, listed, used):
        lines = [f"Each sound has a letter: {listed['letters']}."]
        finals = {a: b for a, b in self.system.get('finals', {}).items() if a in used['letters']}
        if finals:
            lines.append('At the end of a word ' + ', '.join(f'{a} becomes {b}' for a, b in finals.items()) + '.')
        return lines

    def key_abjad(self, listed, used):
        lines = [f"Consonants have letters: {listed.get('letters', '')}."]
        lines.append('Only long vowels are written inside a word: ' + ', '.join(used.get('long', {})) + '.' if used.get('long')
                     else 'Vowels are not written.')
        if 'carrier' in used:
            lines.append(f'A word, or a part of a word spelled on its own, that begins with a vowel starts with {self.carrier}.')
        if 'pairs' in used:
            lines.append(f"One sign stands for two consonants in a row: {listed['pairs']}.")
        finals = {a: b for a, b in self.system.get('finals', {}).items() if a in used.get('letters', {})}
        if finals:
            lines.append('At the end of a word ' + ', '.join(f'{a} becomes {b}' for a, b in finals.items()) + '.')
        return lines + self.key_meaning(listed, used)

    def key_abugida(self, listed, used):
        lines = [f"Consonant letters, each read with the vowel {self.inherent} unless something else is written: {listed.get('letters', '')}."]
        if 'vowels' in listed:
            lines.append('Signs that replace that vowel: ' + ', '.join(f"{self.place_vowel('◌', s)} {v}" for s, v in used['vowels'].items()) + '.'
                         + (' ◌ is the consonant; some signs go before it.' if any(s[0] in self.system.get('left', []) for s in used['vowels']) else ''))
        if 'killer' in listed:
            lines.append(f"A consonant with no vowel after it takes ◌{self.system['killer']}.")
        if 'standing' in listed:
            lines.append(f"Vowels with no consonant before them: {listed['standing']}.")
        return lines

    def key_syllabary(self, listed, used):
        lines = [f"Each sign is a syllable: {listed.get('syllables', '')}."]
        if 'closed' in listed:
            lines.append(f"A consonant after a vowel may have a sign that repeats the vowel (la + am for lam): {listed['closed']}.")
        if 'final' in listed:
            lines.append(f"Sign for a consonant alone: {listed['final']}.")
        if 'bare' in listed:
            lines.append(f"A consonant with no vowel after it is written with these signs: {listed['bare']}.")
        elif self.bare == 'drop':
            lines.append('A consonant with no vowel after it is not written.')
        if self.bare == 'echo':
            lines.append('Any other consonant with no vowel after it is written with the syllable that repeats the vowel before it '
                         '(at the start of a word, the vowel after it).')
        return lines + self.key_meaning(listed, used)

    def key_hangul(self, listed, used):
        return [f"Consonants: {listed.get('letters', '')}. Vowels: {listed.get('vowels', '')}.",
                'Each syllable is one block: consonant, vowel, and a consonant that no vowel follows. A block with no first consonant has ㅇ; '
                'a consonant with no vowel of its own has ㅡ.']

    def key_morphemes(self, listed, used):
        lines = ['Each meaningful part of a word is one sign, whatever its sound; sound changes are not written. The glossary gives the signs of words.']
        endings = used.get('endings', {})
        if endings:
            lines.append('Signs for grammatical parts: ' + ', '.join(f'{s} {key_label(v)}' for s, v in endings.items()) + '.')
        if 'copies' in used:
            lines.append('A word with a repeated part is written with the sign of its root twice.')
        return lines

    def key_maya(self, listed, used):
        lines = [f"It is given in the letters scholars use for glyphs: sound glyphs in small letters, word glyphs in capitals, joined by hyphens. Letters: {listed['letters']}.",
                 'A sound glyph is a vowel or a consonant with a vowel. A consonant with no vowel after it is written with the glyph that repeats the '
                 'vowel before it (at the start of a word, the vowel after it).']
        if 'words' in used:
            lines.append('A word with a word glyph in the glossary uses it whenever its own sounds are unchanged; beginnings and endings are spelled in sound glyphs around it.')
            if self.complement:
                lines.append('A word glyph that ends in a consonant and has no ending is followed by the sound glyph for that consonant.')
        return lines

    def key_meaning(self, listed, used):
        lines = []
        if 'words' in used or self.logograms:
            lines.append('A word with a word sign in the glossary uses it whenever its own sounds are unchanged; beginnings and endings are spelled by sound around it'
                         + (f", and the sign is followed by {self.system['word_sign']}." if self.system.get('word_sign') else '.'))
        # one sign may stand for two kinds, as the cuneiform sign for trees and for things made of wood
        classes = {sign: ' or '.join(k for k, s in self.system['classes'].items() if s == sign) for sign, kind in used.get('classes', {}).items() if kind != 'plural'}
        if classes:
            lines.append(f"A word spelled by sound has a silent sign for its kind of meaning right {self.system['place']} its root: "
                         + ', '.join(f'{s} {k}' for s, k in classes.items()) + '.')
        if self.system.get('plural') in used.get('classes', {}):
            lines.append(f"A noun marked as plural ends with the silent sign {self.system['plural']}.")
        return lines


def second(pair):
    return pair[1]


def nearest(sound, options):
    return min((distance(sound, option), i, option) for i, option in enumerate(options))[2]


def key_label(label):
    """A marker's label as the key gives it: 'subject:one' -> 'subject he, she or it'."""
    kind, _, which = label.partition(':')
    which = {'one': 'he/she/it', 'many': 'they'}.get(which, which)
    return {'agreeing': f'adjective of class {which}', 'plural': f'plural of class {which}', 'class': f'noun of class {which}',
            'own': {'I': 'my', 'you': 'your'}.get(which, f'our ({which})')}.get(kind, f'{kind} {which}') if which else label


def plain_label(label):
    """A marker's label in words: 'subject:we' -> 'subject we'."""
    return label.replace(':', ' ').replace('#', 'number ')
