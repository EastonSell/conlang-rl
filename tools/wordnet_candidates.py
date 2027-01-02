"""Candidate English words from WordNet 3.0: common, mostly one meaning, with meaning type and verb patterns."""
import re
import sys
from collections import defaultdict
from pathlib import Path

NOUN_TYPES = {'person', 'animal', 'artifact', 'food', 'plant', 'body', 'object', 'communication', 'cognition',
              'event', 'location', 'group', 'possession', 'act', 'shape', 'phenomenon'}


def read(folder):
    folder = Path(folder)
    names = {}
    for line in (folder / 'lexnames').read_text().splitlines():
        if line.strip():
            number, name, _ = line.split()
            names[int(number)] = name
    senses = defaultdict(list)
    for line in (folder / 'index.sense').read_text().splitlines():
        key, offset, number, count = line.split()
        lemma, rest = key.split('%')
        part, lex = rest.split(':')[:2]
        if re.fullmatch('[a-z]{2,11}', lemma):
            senses[(lemma, 'a' if part == '5' else {'1': 'n', '2': 'v', '3': 'a', '4': 'r'}[part])].append(
                (int(number), int(count), names[int(lex)], offset))
    spelled, frames = {}, {}
    for part, file in (('n', 'data.noun'), ('v', 'data.verb'), ('a', 'data.adj')):
        for line in (folder / file).read_text().splitlines():
            if line.startswith('  '):
                continue
            a = line.split(' | ')[0].split()
            size = int(a[3], 16)
            words = [a[4 + 2 * i] for i in range(size)]
            spelled[(part, a[0])] = words
            if part == 'v':
                p = 4 + 2 * size
                q = p + 1 + 4 * int(a[p])
                found = defaultdict(set)
                for i in range(int(a[q])):
                    frame, word = int(a[q + 2 + 3 * i]), int(a[q + 3 + 3 * i], 16)
                    for w in (range(size) if word == 0 else [word - 1]):
                        found[words[w].lower()].add(frame)
                frames[a[0]] = found
    return senses, spelled, frames


def candidates(folder, least=2, share=0.5):
    """{'n': {type: [(count, lemma)]}, 'v': {lemma: (count, type, frames)}, 'a': [(count, lemma)]}"""
    senses, spelled, frames = read(folder)
    nouns, verbs, adjectives = defaultdict(list), {}, []
    for (lemma, part), found in senses.items():
        found.sort()
        total = sum(s[1] for s in found)
        _, count, name, offset = found[0]
        if part == 'r' or count < least or count < share * total or lemma not in spelled[(part, offset)]:
            continue
        kind = name.split('.')[1]
        if part == 'n' and kind in NOUN_TYPES:
            nouns[kind].append((count, lemma))
        elif part == 'v':
            verbs[lemma] = (count, kind, frames[offset][lemma])
        elif part == 'a' and name in ('adj.all', 'adj.ppl'):
            adjectives.append((count, lemma))
    return nouns, verbs, adjectives


if __name__ == '__main__':
    nouns, verbs, adjectives = candidates(sys.argv[1])
    for kind, words in sorted(nouns.items()):
        print(f'\n## {kind} {len(words)}\n' + ' '.join(w for _, w in sorted(words, reverse=True)))
    groups = defaultdict(list)
    for lemma, (count, kind, found) in verbs.items():
        tag = ('T' if 8 in found else '') + ('P' if 9 in found else '') + ('I' if 2 in found else '') + ('D' if found & {14, 15} else '')
        if tag:
            groups[(kind, tag)].append((count, lemma))
    print('\n\nVERBS')
    for key, words in sorted(groups.items()):
        print(key, ' '.join(w for _, w in sorted(words, reverse=True)))
    print('\nADJ', len(adjectives), ' '.join(w for _, w in sorted(adjectives, reverse=True)[:700]))
