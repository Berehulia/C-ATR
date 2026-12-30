from operator import itemgetter

import spacy
from spacy.language import Language
from spacy.matcher import Matcher

CHUNK_SIZE = 100_000
WHITESPACE_LOOKBACK = 1_000

WORD = {"TEXT": {"REGEX": "^[a-zA-Z0-9][a-zA-Z0-9–—-]*$"}}
DASH = {"TEXT": {"IN": ["-", "–", "—"]}}
POSSESSIVE = [{"IS_ALPHA": True}, {"TEXT": "'s"}]


def merge_matches(document, matches):
    end = 0
    with document.retokenize() as editor:
        for _, start, stop in sorted(matches, key=itemgetter(1)):
            if start < end:
                continue

            editor.merge(document[start:stop])
            end = stop


@Language.factory("merge_compounds")
class CompoundMerger:
    def __init__(self, nlp, name):
        self.hyphens = Matcher(nlp.vocab)
        self.hyphens.add("hyphen", [[WORD, DASH, WORD]])

        self.possessives = Matcher(nlp.vocab)
        self.possessives.add("possessive", [POSSESSIVE])

    def __call__(self, document):
        hyphens = self.hyphens(document)
        while hyphens:
            merge_matches(document, hyphens)
            hyphens = self.hyphens(document)

        possessives = self.possessives(document)
        if possessives:
            merge_matches(document, possessives)

        return document


def split_text(text):
    start = 0
    while start + CHUNK_SIZE < len(text):
        limit = start + CHUNK_SIZE
        minimum = limit - WHITESPACE_LOOKBACK

        stop = limit
        while stop > minimum and not text[stop - 1].isspace():
            stop -= 1

        if stop == minimum:
            stop = limit

        yield text[start:stop]
        start = stop

    yield text[start:]


def iter_retained_tokens(documents):
    for document in documents:
        for token in document:
            if len(token) <= 1 or not token.text[0].isalnum():
                continue
            if token.like_url or token.like_email:
                continue

            yield token.text, token.lemma_, token.tag_


def tokenize(source, workers, gpu):
    if gpu:
        spacy.require_gpu()

    text = source.read_text(encoding="utf-8").lower()
    chunks = split_text(text)

    nlp = spacy.load("en_core_web_lg", disable=["parser", "ner"])
    nlp.add_pipe("merge_compounds", before="tagger")
    documents = nlp.pipe(chunks, batch_size=1, n_process=workers)

    return iter_retained_tokens(documents)
