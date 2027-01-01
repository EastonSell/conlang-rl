"""Build conlang_rl/data/world.json.gz from the word lists, script lists and three open databases.

    python tools/build_data.py --databases FOLDER

FOLDER holds clones of github.com/cldf-datasets/phoible, github.com/grambank/grambank and github.com/cldf-datasets/wals.
Needs: pip install lemminflect
"""
import argparse
import csv
import gzip
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import history
import script_lists as scripts
import word_lists as words


def rows(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


# words

def english_words():
    from lemminflect import getInflection
    preferred = {'VBD': {'dream': 'dreamed', 'learn': 'learned', 'smell': 'smelled', 'burn': 'burned', 'kneel': 'knelt', 'dive': 'dived',
                         'wake': 'woke', 'shake': 'shook', 'weave': 'wove', 'travel': 'traveled', 'hang': 'hung', 'leap': 'leaped'},
                 'VBG': {'travel': 'traveling'},
                 'NNS': {'roof': 'roofs', 'cactus': 'cacti', 'scarf': 'scarves', 'dwarf': 'dwarves', 'hoof': 'hooves', 'octopus': 'octopuses',
                         'hippopotamus': 'hippopotamuses', 'bus': 'buses', 'mouse': 'mice', 'volcano': 'volcanoes', 'mango': 'mangoes',
                         'buffalo': 'buffaloes', 'flamingo': 'flamingos', 'kangaroo': 'kangaroos', 'staircase': 'staircases', 'stadium': 'stadiums'}}

    def inflect(lemma, tag):
        return preferred.get(tag, {}).get(lemma) or getInflection(lemma, tag=tag, inflect_oov=True)[0]

    out = {'nouns': {}, 'verbs': {}, 'adjectives': sorted(set(words.ADJECTIVES.split()))}
    dropped = []
    for kind, text in words.NOUNS.items():
        for lemma in text.split():
            plural = inflect(lemma, 'NNS')
            if plural == lemma:
                dropped.append(lemma)
            elif lemma not in out['nouns']:
                out['nouns'][lemma] = [plural, kind]
    things_too = set(words.THINGS_TOO.split())

    def add(lemma, frame, kind):
        past = inflect(lemma, 'VBD')
        if past == lemma:
            dropped.append(lemma)
            return
        entry = out['verbs'].setdefault(lemma, {'forms': [inflect(lemma, 'VBZ'), past, inflect(lemma, 'VBG')], 'frames': {}, 'things_too': lemma in things_too})
        entry['frames'][frame] = kind
    for kind, text in words.TRANSITIVE.items():
        for lemma in dict.fromkeys(text.split()):
            add(lemma, 'object', kind)
    for lemma in words.DITRANSITIVE.split():
        add(lemma, 'give', 'concrete')
    for kind, text in words.INTRANSITIVE.items():
        for lemma in dict.fromkeys(text.split()):
            add(lemma, 'alone', kind)
    out['han'] = dict(pair.split(':') for pair in words.HAN.split())
    out['han_grammar'], out['han_numbers'] = words.HAN_GRAMMAR, words.HAN_NUMBERS
    print('dropped because two English forms look alike:', dropped)
    return out


# scripts

def pairs(text):
    parts = text.split()
    return [[parts[i], None if parts[i + 1] == '-' else parts[i + 1]] for i in range(0, len(parts), 2)]


def named(prefix):
    found = []
    for code in range(0x20000):
        name = unicodedata.name(chr(code), '')
        if name.startswith(prefix):
            found.append((chr(code), name[len(prefix):]))
    return found


def split_name(name, sounds):
    """'KHA' -> ('kʰ', 'a'), 'A' -> ('', 'a'), 'N' -> ('n', ''); None when the name is not a plain syllable."""
    vowels = 'AEIOUV' if sounds.get('V') == 'ə̃' else 'AEIOU'  # Cherokee's V is a vowel
    match = re.fullmatch(f'([^{vowels}]*)([{vowels}]*)', name)
    if not match:
        return None
    onset, vowel = match.groups()
    if (onset and onset not in sounds) or (vowel and vowel not in sounds):
        return None
    return sounds[onset] if onset else '', sounds[vowel] if vowel else ''


def letter_sound(name):
    """The sound a letter's name opens with, e.g. MIIM -> m, SHA -> ʃ; Tifinagh YAB -> b."""
    name = name.split()[-1]
    if len(name) > 2 and name[:2] == 'YA' and name[2] not in 'AEIOU':
        name = name[2:]
    for size in (3, 2, 1):
        if name[:size] in scripts.NAME_SOUNDS and len(name) >= size:
            return scripts.NAME_SOUNDS[name[:size]]
    return None


def first_use(letters):
    """Keep a sound only for the first letter that claims it."""
    seen, out = set(), []
    for sign, sound in letters:
        out.append([sign, None if sound in seen else sound])
        seen.add(sound)
    return out


def gardiner(code):
    letters, number, more = re.fullmatch(r'([A-Z]+?)(\d+)([A-Z]?)', code).groups()
    return unicodedata.lookup(f'EGYPTIAN HIEROGLYPH {letters}{int(number):03d}{more}')


def cuneiform(text):
    if text == 'AN THREE TIMES':
        return unicodedata.lookup('CUNEIFORM SIGN ' + text)
    return ''.join(unicodedata.lookup('CUNEIFORM SIGN ' + part) for part in text.split())


def writing_systems():
    out = {}
    for name, text in scripts.ALPHABETS.items():
        out[name] = {'type': 'alphabet', 'letters': first_use(pairs(text))}
    for name, (prefix, limit) in scripts.NAMED_ALPHABETS.items():
        letters = [[sign, letter_sound(rest)] for sign, rest in named(prefix) if 'COMBINING' not in rest and 'SYLLABLE' not in rest][:limit]
        out[name] = {'type': 'alphabet', 'letters': first_use(letters)}
    for name, signs in scripts.INVENTED_ALPHABETS.items():
        out[name] = {'type': 'alphabet', 'letters': [[s, None] for s in signs], 'invented': True}
    for name, text in scripts.ABJADS.items():
        out[name] = {'type': 'abjad', 'letters': first_use(pairs(text))}
    for name, start in scripts.SEMITIC_ABJADS.items():
        out[name] = {'type': 'abjad', 'letters': [[chr(start + i), s] for i, s in enumerate(scripts.NORTHWEST_SEMITIC)]}
    for name, (prefix, sounds) in scripts.NAMED_ABJADS.items():
        letters = named(prefix)
        sounds = [None if s == '-' else s for s in sounds.split()]
        assert len(letters) == len(sounds), (name, len(letters), len(sounds))
        out[name] = {'type': 'abjad', 'letters': [[sign, s] for (sign, _), s in zip(letters, sounds)]}
    out['hebrew']['finals'] = {'כ': 'ך', 'מ': 'ם', 'נ': 'ן', 'פ': 'ף', 'צ': 'ץ'}
    out['greek']['finals'] = {'σ': 'ς'}
    for name, prefix in scripts.ABUGIDAS.items():
        sounds = {**scripts.NAME_SOUNDS, **scripts.OTHER_NAME_SOUNDS.get(name, {})}
        if name not in ('tibetan',):
            sounds['V'] = 'ʋ'
            sounds['C'] = 'tʃ'
        signs = {rest: sign for sign, rest in named(prefix + ' ')}
        consonants, standing, vowel_signs = [], [], []
        for rest, sign in signs.items():
            if rest.startswith('LETTER ') and ' ' not in rest[7:]:
                parsed = split_name(rest[7:], sounds)
                if parsed and parsed[0] and parsed[1] == 'a':
                    consonants.append([sign, parsed[0]])
                elif parsed and not parsed[0]:
                    standing.append([sign, parsed[1]])
            elif rest.startswith('VOWEL SIGN ') and ' ' not in rest[11:]:
                parsed = split_name(rest[11:], sounds)
                if parsed and not parsed[0]:
                    vowel_signs.append([sign, parsed[1]])
        vowel_signs = pairs(scripts.OWN_VOWELS[name]) if name in scripts.OWN_VOWELS else vowel_signs
        killer = next(signs[k] for k in scripts.KILLERS if k in signs)
        out[name] = {'type': 'abugida', 'letters': first_use(consonants), 'inherent': 'a', 'standing': first_use(standing),
                     'vowels': first_use(vowel_signs), 'killer': killer}
    out['balinese']['carrier'] = unicodedata.lookup('BALINESE LETTER AKARA')
    letters, vowels, killer = scripts.THAI
    out['thai'] = {'type': 'abugida', 'letters': first_use(pairs(letters)), 'inherent': 'a', 'standing': [], 'vowels': pairs(vowels), 'killer': killer,
                   'left': ['เ', 'แ', 'โ'], 'carrier': 'อ'}
    for name, (prefix, bare, final) in scripts.SYLLABARIES.items():
        sounds = {**scripts.NAME_SOUNDS, **scripts.OTHER_NAME_SOUNDS.get(name, {})}
        cells, seen = [], set()
        for sign, rest in named(prefix):
            rest = rest.split()[-1] if name == 'linear b' else rest.removeprefix('GLOTTAL ')
            parsed = split_name(rest, sounds)
            if parsed and parsed[1] and parsed not in seen:
                seen.add(parsed)
                cells.append([sign, *parsed])
        system = {'type': 'syllabary', 'cells': cells, 'bare': sounds.get(bare, bare)}
        if final:
            system['final'] = [unicodedata.lookup(prefix + final), 'n']
        if name == 'cherokee':
            system['final'] = [unicodedata.lookup('CHEROKEE LETTER S'), 's']
        out[name] = system
    cells = []
    for item in scripts.MANYOGANA.split():
        sound = item[1:]
        cells.append([item[0], sound[:-1], sound[-1]])
    out['manyogana'] = {'type': 'syllabary', 'cells': cells, 'bare': 'u', 'logograms': 'han'}
    out['kanji and kana'] = {**out['hiragana'], 'logograms': 'han'}
    out['chinese'] = {'type': 'morphemes', 'logograms': 'han'}
    sounds = {**scripts.NAME_SOUNDS, **scripts.OTHER_NAME_SOUNDS['cuneiform']}
    signs = {rest: sign for sign, rest in named('CUNEIFORM SIGN ')}
    cells, closed = [], []
    for rest, sign in signs.items():
        parsed = split_name(rest, sounds)
        if parsed and parsed[1]:
            cells.append([sign, *parsed])
        match = re.fullmatch(r'([AEIU])(SH|[BDGHKLMNPRSTZ])', rest)
        if match:
            closed.append([sign, sounds[match[1]], sounds[match[2]]])
    classes, logograms = scripts.CUNEIFORM
    out['cuneiform'] = {'type': 'syllabary', 'cells': cells, 'closed': closed, 'bare': 'echo', 'place': 'before',
                        'classes': {k: cuneiform(v) for k, v in classes.items()}, 'logograms': {k: cuneiform(v) for k, v in logograms.items()}}
    single, double, classes, strokes, logograms = scripts.HIEROGLYPHS
    parts, pairs_ = single.split(), double.split()
    out['hieroglyphs'] = {'type': 'abjad', 'letters': [[gardiner(parts[i]), parts[i + 1]] for i in range(0, len(parts), 2)],
                          'pairs': [[gardiner(pairs_[i + 1]), pairs_[i][0], pairs_[i][1]] for i in range(0, len(pairs_), 2)],
                          'classes': {k: gardiner(v) for k, v in classes.items()}, 'place': 'after',
                          'plural': gardiner(strokes['plural']), 'word_sign': gardiner(strokes['word sign']),
                          'logograms': {k: gardiner(v) for k, v in logograms.items()}}
    for k, v in scripts.INVENTED_SYLLABARIES.items():
        out[k] = {'type': 'syllabary', 'pool': ''.join(sign for sign, rest in named(v) if ' ' not in rest.replace(' ', '', 3))[:330], 'invented': True}
    for k, (start, count) in scripts.INVENTED_LOGOGRAPHIES.items():
        out[k] = {'type': 'morphemes', 'pool': ''.join(chr(start + i) for i in range(count)), 'invented': True}
    initials, vowels = scripts.HANGUL
    out['hangul'] = {'type': 'hangul', 'letters': [[x[0], x[1:]] for x in initials.split()], 'vowels': [[x[0], None if x[1:] == '-' else x[1:]] for x in vowels.split()]}
    out['maya'] = {'type': 'maya'}
    for name, divider in scripts.DIVIDERS.items():
        out[name]['divider'] = divider
    return out


# languages

def clean(symbol):
    """PHOIBLE writes very narrow symbols and, for some sources, 'x|y'. Keep one, without the finest diacritics."""
    symbol = symbol.split('|')[-1]
    return ''.join(c for c in symbol if c not in '\u0320\u033a\u033b\u031e\u031d\u032a\u0308\u0349\u0348\u0353\u031f')


GRAMBANK = {  # knob -> [(feature, value, option)]
    'order': [], 'adjective': [('GB193', '1', 'before'), ('GB193', '2', 'after'), ('GB193', '3', 'before'), ('GB193', '3', 'after')],
    'numeral': [('GB024', '1', 'before'), ('GB024', '2', 'after'), ('GB024', '3', 'before'), ('GB024', '3', 'after')],
    'demonstrative': [('GB025', '1', 'before'), ('GB025', '2', 'after'), ('GB025', '3', 'before'), ('GB025', '3', 'after')],
    'possessor': [('GB065', '1', 'before'), ('GB065', '2', 'after'), ('GB065', '3', 'before'), ('GB065', '3', 'after')],
    'relative': [('GB328', '1', 'before'), ('GB327', '1', 'after')],
    'adposition': [('GB074', '1', 'before'), ('GB075', '1', 'after')],
    'possession': [('GB430', '1', 'owner prefix'), ('GB432', '1', 'owner suffix'), ('GB431', '1', 'head prefix'), ('GB433', '1', 'head suffix')],
    'question': [('GB262', '1', 'start'), ('GB263', '1', 'end'), ('GB264', '1', 'second'), ('GB286', '1', 'verb suffix'), ('GB260', '1', 'verb first')],
}
YES_NO = {'dual': ['GB043', 'GB317'], 'few': ['GB166', 'GB320'], 'classifiers': ['GB057'], 'concord': ['GB170'], 'clusive': ['GB028'],
          'remote': ['GB309'], 'ongoing': ['GB086', 'GB120', 'GB520'], 'evidential': ['GB323'], 'incorporation': ['GB124'],
          'oblique_case': ['GB072'], 'drop': ['GB522']}
WALS = {
    'adjective': ('87A', {'1': ['before'], '2': ['after'], '3': ['before', 'after']}),
    'numeral': ('89A', {'1': ['before'], '2': ['after'], '3': ['before', 'after']}),
    'demonstrative': ('88A', {'1': ['before'], '2': ['after'], '6': ['before', 'after']}),
    'possessor': ('86A', {'1': ['before'], '2': ['after'], '3': ['before', 'after']}),
    'relative': ('90A', {'1': ['after'], '2': ['before']}),
    'adposition': ('85A', {'1': ['after'], '2': ['before'], '4': ['before', 'after']}),
    'case': ('98A', {'1': ['none'], '2': ['accusative'], '3': ['marked nominative'], '4': ['ergative'], '5': ['tripartite'], '6': ['active']}),
    'case_place': ('51A', {'1': ['suffix'], '2': ['prefix'], '6': ['after'], '7': ['before']}),
    'plural': ('33A', {'1': ['prefix'], '2': ['suffix'], '3': ['vowel change'], '4': ['tone change'], '5': ['full copy'], '6': ['suffix', 'vowel change', 'prefix'],
                       '7': ['before', 'after'], '8': ['suffix'], '9': ['none']}),
    'past': ('69A', {'1': ['prefix'], '2': ['suffix'], '3': ['tone change'], '4': ['prefix', 'suffix']}),
    'negation': ('143A', {'1': ['before'], '2': ['after'], '3': ['prefix'], '4': ['suffix'], '6': ['before', 'after'], '14': ['both sides'], '15': ['both sides', 'before']}),
    'question': ('92A', {'1': ['start'], '2': ['end'], '3': ['second']}),
    'own': ('57A', {'1': ['prefix'], '2': ['suffix'], '3': ['prefix', 'suffix'], '4': ['none']}),
    'classifiers': ('55A', {'1': [False], '2': [True], '3': [True]}),
    'index_alignment': ('100A', {'2': ['accusative'], '3': ['ergative']}),
    'base': ('131A', {'1': [10], '2': [20], '3': [20], '6': ['few']}),
    'syllables': ('12A', {'1': ['simple'], '2': ['moderate'], '3': ['complex']}),
    'evidential': ('77A', {'1': [False], '2': [True], '3': [True]}),
}
ORDERS = {'1': 'SOV', '2': 'SVO', '3': 'VSO', '4': 'VOS', '5': 'OVS', '6': 'OSV'}


def grammar(gb, wals):
    """The options each knob may take in this language; a knob nobody recorded is left out."""
    out = {}
    for knob, rules in GRAMBANK.items():
        options = [option for feature, value, option in rules if gb.get(feature) == value]
        if options:
            out[knob] = list(dict.fromkeys(options))
    for knob, features in YES_NO.items():
        known = [gb.get(f) for f in features if gb.get(f) in ('0', '1')]
        if known:
            out[knob] = ['1' in known]
    for knob, (feature, table) in WALS.items():
        if wals.get(feature) in table and knob not in out:
            out[knob] = table[wals[feature]]
    # word order
    order = wals.get('81A')
    verb_first, verb_middle, verb_last, fixed = (gb.get(f) for f in ('GB131', 'GB132', 'GB133', 'GB136'))
    if order in ORDERS:
        out['order'] = [ORDERS[order]]
    else:
        options = (['VSO', 'VOS'] if verb_first == '1' else []) + (['SVO'] if verb_middle == '1' else []) + (['SOV'] if verb_last == '1' else [])
        if options:
            out['order'] = options
    if order == '7' or fixed == '0':
        out['free_order'] = [order == '7' or [verb_first, verb_middle, verb_last].count('1') > 1]
    elif order in ORDERS or fixed == '1':
        out['free_order'] = [False]
    # articles
    if gb.get('GB020') == '0' or wals.get('37A') in ('4', '5'):
        out['definite'] = ['none']
    elif wals.get('37A') == '3':
        out['definite'] = ['suffix']
    elif gb.get('GB020') == '1':
        options = (['before'] if gb.get('GB022') == '1' else []) + (['after'] if gb.get('GB023') == '1' else [])
        if options:
            out['definite'] = options
    # plural
    if 'plural' not in out:
        if gb.get('GB044') == '1':
            out['plural'] = ['suffix', 'prefix'] if gb.get('GB079') == '1' and gb.get('GB080') == '0' else ['suffix']
        elif gb.get('GB318') == '1':
            out['plural'] = ['before', 'after']
        elif gb.get('GB044') == '0' and gb.get('GB318') == '0':
            out['plural'] = ['none']
    # case
    if 'case' not in out:
        if gb.get('GB070') == '0':
            out['case'] = ['none']
        elif gb.get('GB409') == '1' and gb.get('GB408') != '1':
            out['case'] = ['ergative']
        elif gb.get('GB408') == '1' and gb.get('GB409') != '1':
            out['case'] = ['accusative']
        elif gb.get('GB408') == '1' and gb.get('GB409') == '1':
            out['case'] = ['split']
    # gender
    if 'GB051' in gb and gb['GB051'] != '?':
        kinds = (['sex'] if gb.get('GB051') == '1' else []) + (['animacy'] if gb.get('GB053') == '1' else []) + (
            ['arbitrary'] if gb.get('GB321') == '1' or gb.get('GB192') == '1' else [])
        out['gender'] = kinds or ['none']
    elif wals.get('30A') == '1':
        out['gender'] = ['none']
    elif wals.get('30A'):
        out['gender'] = ['sex'] if wals.get('31A') == '2' else ['animacy', 'arbitrary']
        out['many_classes'] = [wals['30A'] in ('4', '5')]
    # tense
    affixes = (['prefix'] if gb.get('GB079') == '1' else []) + (['suffix'] if gb.get('GB080') == '1' else []) or ['suffix']
    loose = gb.get('GB521') == '1' or gb.get('GB121') == '1'
    for knob, feature in (('past', 'GB083'), ('future', 'GB084')):
        if gb.get(feature) == '1':
            out[knob] = out['past'] if knob == 'past' and 'past' in out else affixes
        elif gb.get(feature) == '0':
            out[knob] = ['before', 'after'] if loose else ['none']
    if wals.get('66A') == '4':
        out['past'] = ['none']
    # agreement
    for knob, before, after in (('subject_index', ('GB090', 'GB092'), ('GB089', 'GB091')), ('object_index', ('GB094',), ('GB093',))):
        known = [gb.get(f) for f in before + after]
        if any(v in ('0', '1') for v in known):
            options = (['prefix'] if any(gb.get(f) == '1' for f in before) else []) + (['suffix'] if any(gb.get(f) == '1' for f in after) else [])
            out[knob] = options or ['none']
    if 'negation' not in out:
        if gb.get('GB137') == '1':
            out['negation'] = ['end']
        elif gb.get('GB138') == '1':
            out['negation'] = ['start']
        elif gb.get('GB107') == '1':
            out['negation'] = affixes
        elif gb.get('GB107') == '0':
            out['negation'] = ['before', 'after']
    if 'question' not in out and gb.get('GB257') == '1':
        out['question'] = ['none']
    if gb.get('GB117') in ('0', '1'):
        out['copula'] = ['verb'] if gb['GB117'] == '1' else ['zero']
    if 'base' not in out:
        if gb.get('GB335') == '1' and gb.get('GB333') != '1':
            out['base'] = [20]
        elif gb.get('GB334') == '1' and gb.get('GB333') != '1':
            out['base'] = [5]
        elif gb.get('GB333') == '1':
            out['base'] = [10]
    if 'possession' not in out and all(gb.get(f) == '0' for f in ('GB430', 'GB431', 'GB432', 'GB433')):
        out['possession'] = ['word', 'none']
    return out


def languages(folder):
    phoible, grambank, wals = (folder / name / 'cldf' for name in ('phoible', 'grambank', 'wals'))
    kinds, features = {}, {}
    for r in rows(phoible / 'parameters.csv'):
        kinds[r['ID']] = r['SegmentClass']
        vector = ''.join((r[c] or '0')[0] for c in list(r)[4:])
        features.setdefault(r['Name'], vector)
        features.setdefault(clean(r['Name']), vector)
    inventories = defaultdict(list)
    for r in rows(phoible / 'values.csv'):
        if r['Marginal'].lower() != 'true':
            inventories[(r['Language_ID'], int(r['Inventory_ID']))].append((clean(r['Value']), kinds[r['Parameter_ID']], '|' in r['Value']))
    best = {}
    for (language, number), sounds in inventories.items():
        rank = (-sum(s[2] for s in sounds), any(s[1] == 'tone' for s in sounds), -number)
        if language not in best or rank > best[language][0]:
            best[language] = (rank, sounds)
    sounds_of = {}
    for language, (_, sounds) in best.items():
        by_kind = defaultdict(list)
        for symbol, kind, _ in sounds:
            plain = [c for c in unicodedata.normalize('NFD', symbol) if unicodedata.category(c).startswith('L') and c not in 'ːˑʰʷʲˠˤʼʱˀˡⁿ']
            if symbol not in by_kind[kind] and (kind != 'vowel' or len(plain) == 1):
                by_kind[kind].append(symbol)
        sounds_of[language] = by_kind
    gb, wv = defaultdict(dict), defaultdict(dict)
    for r in rows(grambank / 'values.csv'):
        gb[r['Language_ID']][r['Parameter_ID']] = r['Value']
    glottocode = {r['ID']: r['Glottocode'] for r in rows(wals / 'languages.csv')}
    for r in rows(wals / 'values.csv'):
        wv[glottocode[r['Language_ID']]].setdefault(r['Parameter_ID'], r['Value'])
    about = {}
    for path in (wals, phoible, grambank):
        for r in rows(path / 'languages.csv'):
            if r['Glottocode']:
                about[r['Glottocode']] = (r['Name'], r.get('Family_name') or r.get('Family_Name') or r.get('Family') or r['Name'])
    out = []
    for code, (name, family) in sorted(about.items()):
        knobs = grammar(gb.get(code, {}), wv.get(code, {}))
        past = code in history.HISTORY
        if past:
            name, script, consonants, vowels, syllables, extra = history.HISTORY[code]
            knobs = {**knobs, 'syllables': [syllables], **extra}
            consonants, vowels, tones = consonants.split(), vowels.split(), []
        elif code in sounds_of and len(knobs) >= 14 and 'order' in knobs:
            sounds = sounds_of[code]
            consonants, vowels, tones = sounds['consonant'], sounds['vowel'], sounds['tone']
            script = history.SCRIPT_OF.get(code)
        else:
            continue
        if len(consonants) < 6 or len(vowels) < 2:
            continue
        out.append({'id': code, 'name': name, 'family': family, 'historical': past, 'script': script, 'consonants': consonants,
                    'vowels': vowels, 'tones': len(tones), 'grammar': knobs})
    families = {'sanskrit': 'Indo-European', 'ashokan prakrit': 'Indo-European', 'gandhari': 'Indo-European', 'old persian': 'Indo-European',
                'hittite': 'Indo-European', 'mycenaean greek': 'Indo-European', 'gothic': 'Indo-European', 'old norse': 'Indo-European',
                'middle egyptian': 'Afro-Asiatic', 'geez': 'Afro-Asiatic', 'classic maya': 'Mayan'}
    for code, family in families.items():
        name, script, consonants, vowels, syllables, extra = history.HISTORY[code]
        if consonants is None:
            consonants, vowels = sounds_of['sans1269']['consonant'], sounds_of['sans1269']['vowel']
        else:
            consonants, vowels = consonants.split(), vowels.split()
        out.append({'id': code, 'name': name, 'family': family, 'historical': True, 'script': script, 'consonants': consonants, 'vowels': vowels,
                    'tones': 0, 'grammar': {**extra, 'syllables': [syllables]}})
    return out, features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--databases', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path(__file__).parents[1] / 'conlang_rl' / 'data' / 'world.json.gz')
    args = parser.parse_args()
    systems = writing_systems()
    found, features = languages(args.databases)
    used = set()
    for language in found:
        if language['script'] not in systems:
            language['script'] = None
        used.update(language['consonants'] + language['vowels'])
    for system in systems.values():
        for key in ('letters', 'standing', 'vowels'):
            used.update(sound for _, sound in system.get(key, []) if sound)
        for key in ('cells', 'closed'):
            used.update(part for cell in system.get(key, []) for part in cell[1:] if part)
    missing = sorted(s for s in used if s not in features)
    print('sounds with no PHOIBLE features:', missing)
    world = {'words': english_words(), 'scripts': systems, 'languages': found, 'features': {s: features[s] for s in sorted(used) if s in features}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(args.out, 'wb', mtime=0) as f:
        f.write(json.dumps(world, ensure_ascii=False, separators=(',', ':')).encode())
    print(f"{len(found)} languages ({sum(l['historical'] for l in found)} historical, {len({l['family'] for l in found})} families), "
          f"{len(systems)} scripts, {len(world['words']['nouns'])} nouns, {len(world['words']['verbs'])} verbs, "
          f"{len(world['words']['adjectives'])} adjectives, {len(world['features'])} sounds, {args.out.stat().st_size / 1e6:.2f} MB")


if __name__ == '__main__':
    main()
