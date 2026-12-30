from collections import defaultdict
from itertools import chain
from math import log, log2
from operator import itemgetter

import pandas as pd

from .candidates import BOUNDARY

WINDOW = 5
SEED_FRACTION = 0.05
RATE_FLOOR = 1e-12
THRESHOLDS = {"wi": 1.0, "chi2": 3.84, "llr": 3.84}


def find_occurrences(tokens, candidates):
    lemmas = [word for word, _ in tokens]
    positions = {term: [] for term in candidates}
    lengths = {len(term.split()) for term in candidates}

    for length in sorted(lengths):
        for start in range(len(tokens) - length + 1):
            term = " ".join(lemmas[start : start + length])
            if term in positions:
                positions[term].append(start)

    return positions


def collect_container_counts(counts):
    containers = defaultdict(list)

    for term, count in counts.items():
        words = term.split()
        for length in range(1, len(words)):
            for start in range(len(words) - length + 1):
                phrase = " ".join(words[start : start + length])
                if phrase in counts:
                    containers[phrase].append(count)

    return containers


def compute_c_values(counts):
    containers = collect_container_counts(counts)

    scores = {}
    for term, count in counts.items():
        container_counts = containers[term]
        penalty = (
            sum(container_counts) / len(container_counts) if container_counts else 0
        )
        length_weight = log2(len(term.split()) + 1)
        scores[term] = length_weight * (count - penalty)

    return dict(sorted(scores.items(), key=itemgetter(1), reverse=True))


def iter_context(tokens, term, starts):
    length = len(term.split())

    for start in starts:
        end = start + length
        left_start = max(0, start - WINDOW)
        left = reversed(tokens[left_start:start])
        right = tokens[end : end + WINDOW]

        for word, tag in chain(left, right):
            if tag in BOUNDARY:
                yield word


def compute_context_weights(tokens, positions, c_values):
    phrases = [term for term in c_values if len(term.split()) >= 2]
    seed_limit = max(1, int(len(phrases) * SEED_FRACTION))
    seeds = phrases[:seed_limit]

    neighbors = defaultdict(set)
    for seed in seeds:
        for word in iter_context(tokens, seed, positions[seed]):
            neighbors[word].add(seed)

    return {word: len(found) / len(seeds) for word, found in neighbors.items()}


def compute_nc_values(tokens, positions, c_values):
    weights = compute_context_weights(tokens, positions, c_values)

    scores = {}
    for term, value in c_values.items():
        context = 0.0
        for word in iter_context(tokens, term, positions[term]):
            context += weights.get(word, 0.0)

        scores[term] = 0.8 * value + 0.2 * context

    return dict(sorted(scores.items(), key=itemgetter(1), reverse=True))


def contrast(target_count, target_total, reference_count, reference_total):
    target_rate = target_count / target_total
    reference_rate = reference_count / reference_total
    wi = target_rate / max(reference_rate, RATE_FLOOR)

    total = target_total + reference_total
    present = target_count + reference_count
    absent = total - present

    cells = (
        (target_count, present * target_total / total),
        (reference_count, present * reference_total / total),
        (target_total - target_count, absent * target_total / total),
        (reference_total - reference_count, absent * reference_total / total),
    )

    chi2 = 0.0
    llr = 0.0
    for observed, expected in cells:
        if expected <= 0:
            continue
        chi2 += (observed - expected) ** 2 / expected
        if observed:
            llr += observed * log(observed / expected)

    sign = -1 if target_rate < reference_rate else 1
    return wi, sign * chi2, sign * 2 * llr


def rank_contrasts(target, target_total, reference, reference_total):
    rows = []
    for term, target_count in target.items():
        reference_count = reference.get(term, 0)
        scores = contrast(target_count, target_total, reference_count, reference_total)
        rows.append(scores)

    frame = pd.DataFrame(rows, index=list(target), columns=list(THRESHOLDS))
    return {method: frame[method].sort_values(ascending=False) for method in THRESHOLDS}
