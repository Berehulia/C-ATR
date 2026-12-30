from collections import deque
from dataclasses import dataclass

from spacy.lang.en.stop_words import STOP_WORDS

BOUNDARY = {
    "CD",
    "JJ",
    "NN",
    "NNS",
    "NNP",
    "RB",
    "VB",
    "VBD",
    "VBG",
    "VBN",
    "VBP",
    "VBZ",
}
INTERNAL = {"JJ", "NN", "NNP"}
MAX_LENGTH = 4


@dataclass(slots=True)
class Candidate:
    length: int
    forms: str | set[str]
    count: int = 1
    raw: int = 0

    def record(self, surface):
        self.count += 1

        if isinstance(self.forms, set):
            self.forms.add(surface)
        elif self.forms != surface:
            self.forms = {self.forms, surface}

    def render_forms(self):
        if isinstance(self.forms, str):
            return self.forms
        return ",".join(sorted(self.forms))


def iter_candidate_spans(tokens):
    window = deque(maxlen=MAX_LENGTH)

    for surface, lemma, tag in tokens:
        window.appendleft((surface, lemma, tag))
        if tag not in BOUNDARY:
            continue

        term = ""
        form = ""
        for length, (left_surface, left_lemma, left_tag) in enumerate(window, start=1):
            if length == 1:
                term = left_lemma
                form = left_surface
            else:
                term = f"{left_lemma} {term}"
                form = f"{left_surface} {form}"

            can_start = left_tag in BOUNDARY
            if can_start and any(word not in STOP_WORDS for word in term.split()):
                yield term, form, length

            if length > 1 and left_tag not in INTERNAL:
                break


def collect_candidates(tokens):
    candidates = {}

    for term, form, length in iter_candidate_spans(tokens):
        candidate = candidates.get(term)
        if candidate is None:
            candidates[term] = Candidate(length, form)
        else:
            candidate.record(form)

    return candidates


def count_raw(tokens, candidates):
    window = deque(maxlen=MAX_LENGTH)

    for _, lemma, _ in tokens:
        window.appendleft(lemma)
        term = ""

        for word in window:
            term = word + " " + term if term else word
            candidate = candidates.get(term)
            if candidate is not None:
                candidate.raw += 1


def order_candidates(candidates):
    def frequency_key(term):
        candidate = candidates[term]
        return -candidate.count, candidate.length

    return sorted(candidates, key=frequency_key)
