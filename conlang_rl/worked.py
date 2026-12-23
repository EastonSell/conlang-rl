"""Worked solutions to the generator's puzzles, written by a program: no model and no API calls.

    python -m conlang_rl.worked --count 10000 --out data/worked.jsonl
    python -m conlang_rl.worked --show 7000003 --mode olympiad --direction to_language

The generator knows each language, but a solution may only use what its prompt shows. In olympiad mode every root,
marker, sound change and order rule is cited from an example sentence that shows it, and a puzzle whose examples do not
pin a needed form down gives no solution. In grammar mode the forms come from the sketch and the glossary.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

from . import conlang_gen as gen
from .puzzles import BUCKETS

FIRST_SEED = 2 * 10**9  # RL draws from 10**9 up, the published dataset from 100,000 and 500,000
ROLES = {"S": "subject", "O": "object", "V": "verb"}
SLOTS = {"plural": "plural", "case": "case", "definite": '"the"', "tense": "tense", "negation": "negation",
         "agreement": "agreement", "possessed": "possession", "genitive": "possession"}
CHANGES = {"VV": "a vowel meets a suffix vowel", "stopV": "p, t or k meets a suffix vowel",
           "CC": "a consonant meets a suffix consonant"}


class Underivable(Exception):
    """The examples do not show enough to justify a form the answer needs."""


# sentences with every word taken apart

@dataclass
class Step:
    name: str  # the marker, or 'plural' for reduplication
    form: str
    side: str  # prefix | suffix | before | after
    result: str
    change: str | None = None


@dataclass
class Word:
    text: str
    kind: str  # noun | verb | adjective | number | marker
    lemma: str
    stem: str
    noun: str | None = None  # the noun whose class its markers follow
    irregular: str | None = None  # plural | past
    steps: list[Step] = field(default_factory=list)
    atoms: set = field(default_factory=set)
    host: Word | None = None  # for a marker written as its own word: the word it belongs to


@dataclass
class Span:
    words: list[Word]
    atoms: set


@dataclass
class Sentence:
    words: list[Word]
    parts: dict  # role -> its words
    order: str
    spans: list[Span]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def atoms(self) -> set:
        return set().union(*(s.atoms for s in self.spans))


def _suffix(language, word: Word, name: str, form: str) -> None:
    before = word.text
    word.text = gen.attach_suffix(language, before, form, word.atoms)
    context = gen.boundary(before[-1], form[0])
    rule = language.sandhi[context] if context else None
    change = {None: None, "delete": f"final {before[-1]} drops", "glide": "y goes between",
              "voice": f"{before[-1]} becomes {gen.VOICED.get(before[-1])}",
              "epenthesis": f"{language.epenthetic} goes between"}[rule]
    word.steps.append(Step(name, form, "suffix", word.text, change))


def _inflect(language, word: Word, features: dict, slots) -> list[Word]:
    """gen.inflect, keeping every step: the word with the markers written apart from it, in order."""
    before, after, attached = [], [], {side: [] for side in gen.PLACEMENTS}
    for slot in slots:
        name = features.get(slot)
        if name is None:
            continue
        side = placement = language.placement(slot)
        if placement == "reduplication":
            side, form, shown = "prefix", gen.first_syllable(word.stem), "reduplication"
        else:
            form = shown = gen.harmonize(language.markers[name], word.stem, language.harmony)
        if side == "prefix":
            word.text = gen.attach_prefix(language, word.text, form, word.atoms)
            word.steps.append(Step(name, form, side, word.text))
        elif side == "suffix":
            _suffix(language, word, name, form)
        else:
            marker = Word(form, "marker", name, form, noun=word.noun, atoms={(name, shown)}, host=word)
            word.steps.append(Step(name, form, side, word.text))
            before.insert(0, marker) if side == "before" else after.append(marker)
        word.atoms.add((name, shown))
        word.atoms.update(("stack", inner, slot) for inner in attached[side])
        attached[side].append(slot)
    return [*before, word, *after]


def _noun_phrase(language, phrase, case, spans: list, genitive: bool = False) -> list[Word]:
    noun_class, extra = language.class_of[phrase.noun], set()
    word = Word("", "noun", phrase.noun, language.roots[phrase.noun], noun=phrase.noun, atoms={("root", phrase.noun)})
    features = {"case": case, "definite": "definite" if phrase.definite else None,
                "possessed": "possessed" if phrase.possessor and language.possession == "possessed" else None,
                "genitive": "genitive" if genitive else None}
    if phrase.plural and not (phrase.count and not language.numeral_plural):
        irregular = language.irregular.get(f"{phrase.noun}:plural")
        if irregular:
            word.stem, word.irregular = irregular, "plural"
            word.atoms.add(("irregular", phrase.noun, "plural"))
        else:
            features["plural"] = gen.plural_name(language, noun_class)
            if features["plural"] != "plural":
                word.atoms.add(("class", phrase.noun))
    word.text = word.stem
    marked = _inflect(language, word, features, (*language.noun_slots, "possessed", "genitive"))
    at = marked.index(word)
    before, after, core = marked[:at], marked[at + 1:], [word]
    if phrase.adjective:
        root = language.roots[phrase.adjective]
        adjective = Word(root, "adjective", phrase.adjective, root, noun=phrase.noun, atoms={("root", phrase.adjective)})
        if language.classes > 1:
            name = f"adjective:{noun_class}"
            form = gen.harmonize(language.markers[name], root, language.harmony)
            adjective.atoms.update({(name, form), ("class", phrase.noun)})
            _suffix(language, adjective, name, form)
        spans.append(Span([adjective], adjective.atoms))
        core = [adjective, word] if language.adjective == "before" else [word, adjective]
        extra.update(("with adjective", slot) for slot, name in features.items() if name)
        extra.add(("with adjective", "bare"))
    if phrase.count:
        lemma = gen.NUMERALS[phrase.count]
        number = Word(language.roots[lemma], "number", lemma, language.roots[lemma], atoms={("root", lemma)})
        spans.append(Span([number], number.atoms))
        extra.add(("numeral", language.numeral_position, language.numeral_plural))
        if phrase.adjective:
            extra.add(("numeral with adjective",))
        core = [number, *core] if language.numeral_position == "before" else [*core, number]
    if phrase.possessor:
        owner = _noun_phrase(language, phrase.possessor, None, spans, genitive=language.possession == "genitive")
        if language.possession == "word":
            link = language.markers["possession"]
            marker = Word(link, "marker", "possession", link)
            owner = [*owner, marker] if language.possessor_position == "before" else [marker, *owner]
            extra.add(("possession", link))
        extra.add(("possessor", language.possessor_position, language.possession))
        if phrase.adjective or phrase.count:
            extra.add(("possessor with modifiers",))
        core = [*owner, *core] if language.possessor_position == "before" else [*core, *owner]
    words = [*before, *core, *after]
    if phrase.relative:
        clause = _relative_clause(language, phrase, extra, spans)
        words = [*clause, *words] if language.relative_position == "before" else [*words, *clause]
    spans += [Span([word], word.atoms), *(Span([m], m.atoms) for m in (*before, *after)), Span(words, extra)]
    return words


def _verb(language, verb, tense, negated, subject, spans: list) -> list[Word]:
    word = Word("", "verb", verb, language.roots[verb], noun=subject.noun, atoms={("root", verb)})
    features = {"tense": None if tense == "present" else tense, "negation": "negation" if negated else None}
    if language.agreement == "number" and subject.plural:
        features["agreement"] = "agreement"
    elif language.agreement == "class":
        features["agreement"] = f"agreement:{language.class_of[subject.noun]}"
        word.atoms.add(("class", subject.noun))
    irregular = language.irregular.get(f"{verb}:past") if tense == "past" else None
    if irregular:
        word.stem, word.irregular, features["tense"] = irregular, "past", None
        word.atoms.add(("irregular", verb, "past"))
    word.text = word.stem
    words = _inflect(language, word, features, language.verb_slots)
    spans += [Span([w], w.atoms) for w in words]
    return words


def _relative_clause(language, head, atoms: set, spans: list) -> list[Word]:
    relative = head.relative
    is_subject = relative.head_role == "subject"
    subject = head if is_subject else relative.other
    marked = "accusative" if is_subject else "ergative"
    parts = {"O" if is_subject else "S": _noun_phrase(language, relative.other,
                                                      "case" if language.case == marked else None, spans)}
    parts["V"] = _verb(language, relative.verb, relative.tense, False, subject, spans)
    words = [w for role in language.order if role in parts for w in parts[role]]
    form = language.markers["relative"]
    marker = Word(form, "marker", "relative", form)
    atoms.update({("relative", relative.head_role), ("relative", form),
                  ("relative order", language.relative_position, language.relativizer_position)})
    return [marker, *words] if language.relativizer_position == "before" else [*words, marker]


def annotate(language, clause, order=None) -> Sentence:
    """gen.realize, keeping how each word was made and which words show which fact."""
    spans: list[Span] = []
    transitive = clause.object is not None
    parts = {"S": _noun_phrase(language, clause.subject, "case" if language.case == "ergative" and transitive else None, spans)}
    if transitive:
        parts["O"] = _noun_phrase(language, clause.object, "case" if language.case == "accusative" else None, spans)
    parts["V"] = _verb(language, clause.verb, clause.tense, clause.negated, clause.subject, spans)
    if language.free_order:
        order, shown = order or ("SOV" if transitive else "SV"), "free"
    else:
        order = shown = language.order if transitive else language.order.replace("O", "")
    words = [w for role in order for w in parts[role]]
    heads = [next(w for w in parts[role] if w.kind == ("verb" if role == "V" else "noun")
                  and w.lemma == {"S": clause.subject.noun, "V": clause.verb}.get(role, clause.object and clause.object.noun))
             for role in order]
    spans.append(Span(heads, {("order", shown)}))
    if clause.question:
        form = language.markers["question"]
        marker = Word(form, "marker", "question", form)
        spans.append(Span([marker], {("question", form, language.question)}))
        words = [marker, *words] if language.question == "initial" else [*words, marker]
    return Sentence(words, parts, order, spans)


# words into text

def label(name: str, noun: str | None = None) -> str:
    """A marker's meaning, in a word or two."""
    base = name.split(":")[0]
    if base == "agreement":
        return "plural subject" if name == "agreement" else f"{noun} as subject"
    if base == "adjective":
        return f"describes {noun}"
    return {"definite": "the", "case": "case", "negation": "not", "genitive": "owner", "possessed": "owned"}.get(base, base)


def shown_form(step: Step, reduplicated: bool) -> str:
    if reduplicated:
        return "repeat the root's first syllable"
    return {"prefix": f"prefix {step.form}-", "suffix": f"suffix -{step.form}",
            "before": f"word {step.form} before", "after": f"word {step.form} after"}[step.side]


def gloss(word: Word) -> str:
    marks = ([word.irregular] if word.irregular else []) + [label(s.name, word.noun) for s in word.steps]
    return f"[{', '.join([word.lemma, *marks])}]"


def taken_apart(word: Word) -> str:
    """' = pu+wud' with any sound change, or nothing for a bare root."""
    joined = [s for s in word.steps if s.side in ("prefix", "suffix")]
    if not joined:
        return ""
    pieces = [s.form for s in reversed(joined) if s.side == "prefix"] + [word.stem] + [s.form for s in joined if s.side == "suffix"]
    changes = [s.change for s in joined if s.change]
    return f" = {'+'.join(pieces)}" + (f" ({'; '.join(changes)})" if changes else "")


def cite(number: int, word: Word) -> str:
    if word.host:
        return f"#{number} {word.text} with {word.host.text} {gloss(word.host)}"
    return f"#{number} {word.text} {gloss(word)}{taken_apart(word)}"


def cite_span(number: int, span: Span) -> str:
    return cite(number, span.words[0]) if len(span.words) == 1 and span.words[0].kind != "marker" else \
        f"#{number} {' '.join(w.text for w in span.words)}"


def marks(word: Word) -> set:
    return {s.name for s in word.steps} | ({word.irregular} if word.irregular else set())


def class_link(seen: list[tuple], noun: str, marker: str) -> list[tuple] | None:
    """The shortest chain of (noun, marker, sentence) sightings that ties a noun to a class marker, or None."""
    queue, reached = deque([(noun, [])]), {noun}
    while queue:
        node, path = queue.popleft()
        if node == marker:
            return path
        for edge in seen:
            for here, there in ((edge[0], edge[1]), (edge[1], edge[0])):
                if here == node and there not in reached:
                    reached.add(there)
                    queue.append((there, [*path, edge]))
    return None


# the argument

class Argument:
    """The lines that establish every fact the target needs, from the examples or from the grammar sketch."""

    def __init__(self, language, target: Sentence, examples: list[Sentence], mode: str, to_language: bool):
        self.language, self.target, self.examples = language, target, examples
        self.olympiad, self.to_language = mode == "olympiad", to_language
        self.lines: list[str] = []
        self.evidence: dict[tuple, list[int]] = {}
        self.forms: list[str] = []
        self.words = [w for s in target.spans for w in s.words if len(s.words) == 1 and w.kind != "marker"]
        self.seen_words = [(n, w) for n, e in enumerate(examples, 1) for w in e.words if w.kind != "marker"]

    def record(self, atom, numbers) -> None:
        known = self.evidence.setdefault(atom, [])
        known += [n for n in numbers if n not in known]

    def line(self, claim: str, cites: list[str], source: str = "") -> None:
        text = f"- {claim}" + (f": {'; '.join(dict.fromkeys(cites))}" if cites else source)
        if text not in self.lines:
            self.lines.append(text)

    def pair(self, form: str, meaning: str) -> str:
        return f"{meaning} = {form}" if self.to_language else f"{form} = {meaning}"

    def roots(self) -> None:
        done = set()
        for w in self.words:
            if (w.lemma, w.stem) in done:
                continue
            done.add((w.lemma, w.stem))
            meaning = f"{w.irregular} of {w.lemma}, irregular" if w.irregular else w.lemma
            self.forms.append(w.stem)
            if not self.olympiad:
                self.line(self.pair(w.stem, meaning), [], " (glossary)")
                continue
            found = [(n, e) for n, e in self.seen_words if e.lemma == w.lemma and e.stem == w.stem]
            if not found:
                raise Underivable(f"root of {w.lemma}")
            found.sort(key=lambda f: len(f[1].steps))
            picked = list({e.text: (n, e) for n, e in reversed(found)}.values())[::-1][:3]
            numbers = [n for n, _ in picked]
            self.record(("root", w.lemma), numbers)
            if w.irregular:
                self.record(("irregular", w.lemma, w.irregular), numbers)
            self.line(self.pair(w.stem, meaning), [cite(n, e) for n, e in picked])

    def markers(self) -> None:
        for w in self.words:
            for step in w.steps:
                reduplicated = step.name == "plural" and self.language.plural == "reduplication"
                atom = (step.name, "reduplication" if reduplicated else step.form)
                if not self.olympiad:
                    if not reduplicated:
                        self.forms.append(self.language.markers[step.name])
                    raw = step if reduplicated else Step(step.name, self.language.markers[step.name], step.side, "")
                    self.line(self.pair(shown_form(raw, reduplicated), self.meaning(step.name, w)), [])
                    continue
                if atom in self.evidence:
                    continue
                found = [(n, e) for n, e in self.seen_words if atom in e.atoms]
                n, best, contrast = min(((n, e, self.contrast(e, step.name)) for n, e in found),
                                        key=lambda f: (f[2] is None, len(f[1].steps), f[0]))
                affix = step.side in ("prefix", "suffix")
                second = "" if contrast or not affix or reduplicated else self.second_word(best, atom)
                self.record(atom, [n])
                cites = [cite(n, best) if step.side in ("prefix", "suffix") else
                         f"#{n} {step.form} with {best.text} {gloss(best)}"]
                if contrast:
                    cites.append(f"compare {cite(*contrast)}")
                elif second:
                    cites.append(second)
                self.line(self.pair(shown_form(step, reduplicated), self.meaning(step.name, w)), cites)

    def meaning(self, name: str, word: Word) -> str:
        base = name.split(":")[0]
        if base == "case":
            return "object" if self.language.case == "accusative" else "subject of a verb with an object"
        if ":" in name and base == "plural":
            return f"plural for {word.noun}"
        return label(name, word.noun)

    def contrast(self, word: Word, name: str):
        """The same root without this marker, differing in as little else as possible."""
        others = [(n, e) for n, e in self.seen_words if e.lemma == word.lemma and e.stem == word.stem and name not in marks(e)]
        return min(others, key=lambda f: (len(marks(f[1]) ^ marks(word)), f[0]), default=None)

    def second_word(self, word: Word, atom: tuple) -> str:
        """What tells an affix from its root when the root is never seen without it: another word with the same affix,
        or with the form it takes after other vowels."""
        others = [(n, e) for n, e in self.seen_words if e.text != word.text and e.lemma != word.lemma]
        for n, e in others:
            if atom in e.atoms:
                return f"also {cite(n, e)}"
        for n, e in others:
            if any(s.name == atom[0] for s in e.steps):
                return f"the same marker after other vowels is {cite(n, e)}"
        raise Underivable(f"where the root ends and {atom[1]} begins")

    def classes(self) -> None:
        uses = dict.fromkeys((w.noun, s.name) for w in self.words for s in w.steps if ":" in s.name)
        if not self.olympiad:
            for noun in dict.fromkeys(noun for noun, _ in uses):
                rule = "people and animals are" if self.language.class_of[noun] == 0 else "things are"
                source = f" ({rule} that class)" if self.language.semantic_classes else " (glossary)"
                self.line(f"{noun} is class {self.language.class_of[noun] + 1}", [], source)
            return
        sightings = {(w.noun, s.name, n): w for n, w in self.seen_words for s in w.steps if ":" in s.name}
        for noun, name in uses:
            chain = class_link(list(sightings), noun, name)
            if chain is None:
                raise Underivable(f"class of {noun}")
            self.record(("class", noun), [chain[0][2]])
            cites = [cite(edge[2], sightings[edge]) for edge in chain]
            kind = {"plural": "plural", "agreement": "verb", "adjective": "adjective"}[name.split(":")[0]]
            self.line(f"{noun} takes that {kind} marker" if len(chain) == 1 else
                      f"{noun} shares its markers with {chain[-1][0]}, so it takes the same {kind} marker", cites)

    def structure(self) -> None:
        """Sound changes, marker order, word order and the rest: one line per claim, citing whatever shows it."""
        atoms = set().union(*(s.atoms for s in self.target.spans))
        kinds = ["boundary", "prefix boundary", "stack", "with adjective", "numeral", "numeral with adjective", "possession",
                 "possessor", "possessor with modifiers", "relative", "relative order", "question", "order"]
        for kind in kinds:
            for atom in sorted((a for a in atoms if a[0] == kind), key=str):
                claim = self.claim(atom)
                if not self.olympiad:
                    if claim and kind not in ("prefix boundary", "with adjective") or atom == ("with adjective", "bare"):
                        self.line(claim, [])
                    if atom[0] in ("possession", "question"):
                        self.forms.append(atom[1])
                    if kind == "relative" and atom[1] not in ("subject", "object"):
                        self.forms.append(atom[1])
                    continue
                n, span = min(((n, s) for n, e in enumerate(self.examples, 1) for s in e.spans if atom in s.atoms),
                              key=lambda f: (len(f[1].words), f[0]))
                self.record(atom, [n])
                self.line(claim, [cite_span(n, span)])

    def claim(self, atom) -> str:
        lang, kind = self.language, atom[0]
        if kind == "boundary":
            rule = {None: "nothing changes", "delete": "the first vowel drops", "glide": "y goes between",
                    "voice": "it becomes b, d or g", "epenthesis": f"{lang.epenthetic} goes between"}[atom[2]]
            return f"when {CHANGES[atom[1]]}, {rule}"
        if kind == "prefix boundary":
            return "no sound change after a prefix"
        if kind == "stack":
            return f"{SLOTS[atom[1]]} marking is closer to the root than {SLOTS[atom[2]]}"
        if kind == "with adjective":
            if atom[1] in ("bare", "possessed", "genitive"):
                return f"the adjective comes {lang.adjective} the noun"
            return f"with an adjective, the {SLOTS[atom[1]]} marking " + (
                "goes outside both words" if lang.placement(atom[1]) in ("before", "after") else "stays on the noun")
        if kind == "numeral":
            return f"the number comes {atom[1]} the noun, which {'still takes' if atom[2] else 'takes no'} plural marking"
        if kind == "numeral with adjective":
            return "the number goes outside the adjective"
        if kind == "possession":
            return self.pair(f"word {atom[1]} between owner and owned", "possession")
        if kind == "possessor":
            return f"the owner comes {atom[1]} what it owns"
        if kind == "possessor with modifiers":
            return "the owner goes outside adjectives and numbers"
        if kind == "relative":
            if atom[1] in ("subject", "object"):
                return f"a relative clause leaves out its {atom[1]} when that is the noun described"
            return self.pair(f"word {atom[1]}", "that (relative clause)")
        if kind == "relative order":
            return f"the relative clause comes {atom[1]} its noun, with its marker at the {'start' if atom[2] == 'before' else 'end'}"
        if kind == "question":
            return self.pair(f"word {atom[1]} at the {'start' if atom[2] == 'initial' else 'end'}", "yes/no question")
        return "word order is free" if atom[1] == "free" else f"word order: {', '.join(ROLES[r] for r in atom[1])}"

    def build(self) -> None:
        self.roots()
        self.markers()
        self.classes()
        self.structure()


# the solution

def features(phrase) -> str:
    said = [phrase.noun, "plural" if phrase.plural else "singular",
            f"owned by ({features(phrase.possessor)})" if phrase.possessor else "the" if phrase.definite else 'no "the"']
    if phrase.adjective:
        said.append(phrase.adjective)
    if phrase.count:
        said.append(gen.NUMERALS[phrase.count])
    if phrase.relative:
        r = phrase.relative
        said.append(f"the {r.head_role} of ({r.verb}, {r.tense}; {'object' if r.head_role == 'subject' else 'subject'}: {features(r.other)})")
    return ", ".join(said)


def outline(clause) -> list[str]:
    verb = [clause.verb, clause.tense, *(["not"] if clause.negated else []), *(["yes/no question"] if clause.question else [])]
    return [f"- subject: {features(clause.subject)}", f"- verb: {', '.join(verb)}",
            *([f"- object: {features(clause.object)}"] if clause.object else [])]


def letters(word: str, script: str) -> str:
    """'p=פ v=ט p=ף', the letters as written."""
    shown = gen.write(word, script)
    sounds = (["-"] if word[0] in gen.VOWELS else []) + list(gen.skeleton(word))
    return " ".join(f"{s}={c}" for s, c in zip(sounds, shown, strict=True))


def made(language, word: Word, grammar: bool) -> str:
    """'bird: fuv → vufuv (the)', a step per marker."""
    out = f"{word.lemma}: {word.stem}"
    for step in word.steps:
        if step.side in ("before", "after"):
            continue
        notes = [label(step.name, word.noun)]
        raw = language.markers.get(step.name, step.form)
        if grammar and raw != step.form and not (step.name == "plural" and language.plural == "reduplication"):
            notes.append(f"{raw} is {step.form} here, by the root's last vowel")
        if step.change:
            notes.append(step.change)
        out += f" → {step.result} ({'; '.join(notes)})"
    return out


def meaning_of(word: Word) -> str:
    if word.kind != "marker":
        return " + ".join(gloss(word)[1:-1].split(", "))
    return {"possession": "possession", "question": "yes/no question", "relative": "that"}.get(word.lemma) or \
        f"{label(word.lemma, word.noun)}, with {word.host.text}"


def reason(language, clause, target: Sentence, argument: Argument, direction: str, answer: str, mode: str) -> str:
    abjad, grammar = language.script != "latin", mode == "grammar"
    source = "the grammar and glossary" if grammar else "the examples"
    unique = list({(w.text, w.lemma, id(w.host)): w for w in target.words}.values())
    if direction == "to_language":
        out = [f"I need to say: {gen.english(clause)}", *outline(clause), "", f"What {source} show:", *argument.lines, "", "Build the words:"]
        out += [f"- {made(language, w, grammar)}" for w in unique if w.kind != "marker"]
        out += ["", "Put them in order:"]
        out += [f"- {ROLES[role]}: {' '.join(w.text for w in target.parts[role])}" for role in target.order]
        if clause.question:
            out.append(f"- question word: {language.markers['question']}")
        out.append(f"Together: {target.text}")
        if abjad:
            out += ["", f"Write it in {language.script.capitalize()} letters, consonants only:"]
            out += [f"- {t}: {letters(t, language.script)} → {gen.write(t, language.script)}" for t in dict.fromkeys(w.text for w in target.words)]
        return "\n".join([*out, "", f"The translation is {answer}"])
    out = [f"I need to read: {gen.written(language, target.text)}"]
    if abjad:
        out += ["", "Its consonants:"]
        out += [f"- {gen.write(t, language.script)}: {letters(t, language.script)}"
                for t in dict.fromkeys(w.text for w in target.words)]
    out += ["", f"What {source} show:", *argument.lines, "", "Read the words:"]
    for w in unique:
        spelled = f"{gen.write(w.text, language.script)} fits " if abjad else ""
        out.append(f"- {spelled}{w.text}{taken_apart(w)}: {meaning_of(w)}")
    out += ["", "Put it together:"]
    out += [f"- {ROLES[role]}: {' '.join(w.text for w in target.parts[role])}" for role in target.order]
    return "\n".join([*out, "So the sentence says:", *outline(clause), "", f"The translation is: {answer}"])


def solve(seed: int, mode: str, direction: str, script: str = "latin") -> dict | None:
    """A puzzle with its worked solution, or None when the seed gives no puzzle or the examples leave a form open."""
    puzzle = gen.build_puzzle(seed, mode, direction, script)
    if puzzle is None:
        return None
    rng, language, vocabulary, _, clause, order = gen.draw(seed, direction, script)
    needed = gen.realize(language, clause, order)[1]
    examples = gen.choose_examples(rng, language, vocabulary, clause, needed, mode)
    rng.shuffle(examples)
    target = annotate(language, clause, order)
    argument = Argument(language, target, [annotate(language, c, o) for c, o in examples], mode, direction == "to_language")
    try:
        argument.build()
    except Underivable:
        return None
    reasoning = reason(language, clause, target, argument, direction, puzzle["answer"], mode)
    return {"puzzle": puzzle, "examples": examples, "evidence": argument.evidence, "forms": argument.forms, "reasoning": reasoning,
            "completion": f"<think>\n{reasoning}\n</think>\n\n<answer>{puzzle['answer']}</answer>"}


# a file of them

def row(job: tuple[int, tuple]) -> dict | None:
    seed, (mode, script, direction) = job
    solved = solve(seed, mode, direction, script)
    if solved is None or solved["puzzle"]["split"] != "train":  # never a language of the benchmark's kind
        return None
    puzzle = solved["puzzle"]
    return {"id": puzzle["id"], "seed": seed, "mode": mode, "script": script, "direction": direction,
            "prompt": puzzle["prompt"], "answer": puzzle["answer"], "completion": solved["completion"]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=10_000, help="solutions to write")
    ap.add_argument("--olympiad", type=float, default=0.5, help="share of them that are olympiad puzzles")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=int, default=FIRST_SEED, help="first generator seed")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--show", type=int, metavar="SEED", help="print one puzzle and its solution instead")
    ap.add_argument("--mode", choices=gen_choices(0), default="olympiad")
    ap.add_argument("--script", choices=gen_choices(1), default="latin")
    ap.add_argument("--direction", choices=gen_choices(2), default="to_language")
    args = ap.parse_args(argv)
    if args.show is not None:
        solved = solve(args.show, args.mode, args.direction, args.script)
        if solved is None:
            raise SystemExit("This seed gives no solution; try another.")
        print(solved["puzzle"]["prompt"], "\n\n" + solved["completion"])
        return
    if args.out is None:
        raise SystemExit("--out is required")
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose another name")
    if not 0 <= args.olympiad <= 1:
        raise SystemExit("--olympiad is a share between 0 and 1")
    olympiad = round(args.count * args.olympiad)
    left = {}
    for mode, share in (("grammar", args.count - olympiad), ("olympiad", olympiad)):
        buckets = [b for b in BUCKETS if b[0] == mode]
        left |= {b: share // len(buckets) + (i < share % len(buckets)) for i, b in enumerate(buckets)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".tmp")
    seed = args.start
    with Pool(args.workers) as pool, open(partial, "w", encoding="utf-8") as f:
        while any(left.values()):
            jobs = []
            for bucket in (b for b in BUCKETS if left[b]):
                size = min(500, left[bucket] * 2)
                jobs += [(s, bucket) for s in range(seed, seed + size)]
                seed += size
            for r in pool.imap(row, jobs, chunksize=8):
                if r and left[(r["mode"], r["script"], r["direction"])]:
                    left[(r["mode"], r["script"], r["direction"])] -= 1
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial.replace(args.out)
    print(f"{args.count:,} worked solutions in {args.out} (seeds {args.start:,} to {seed - 1:,})")


def gen_choices(position: int) -> list[str]:
    return list(dict.fromkeys(b[position] for b in BUCKETS))


if __name__ == "__main__":
    main()
