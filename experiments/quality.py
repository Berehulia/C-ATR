import pandas as pd

from experiments import RESULTS
from pipeline.corpora import ACTER, fetch_corpora, load_gold
from pipeline.evaluation import evaluate, majority_cutoff
from pipeline.preparation import (
    is_prepared,
    load_counts,
    load_total,
    prepare,
    read_tokens,
)
from pipeline.scoring import (
    THRESHOLDS,
    compute_c_values,
    compute_nc_values,
    find_occurrences,
    rank_contrasts,
)


def baselines(target, gold):
    tokens = [(lemma, tag) for _, lemma, tag in read_tokens(target)]
    raw_counts = load_counts(target, raw=True)

    c_values = compute_c_values(raw_counts)
    positions = find_occurrences(tokens, raw_counts)
    nc_values = compute_nc_values(tokens, positions, c_values)

    for method, scores in (("c", c_values), ("nc", nc_values)):
        cutoff = majority_cutoff(scores)
        selected = {term for term, value in scores.items() if value > cutoff}

        rounded = {term: float(f"{score:.4f}") for term, score in scores.items()}
        ranking = pd.Series(rounded).sort_values(ascending=False)

        yield from evaluate(target, "none", method, ranking, cutoff, selected, gold)


def write_overlap(gold, output):
    overlap = {}
    for domain in ACTER:
        terms = gold[domain]["all"]
        overlap[domain] = {other: len(terms & gold[other]["all"]) for other in ACTER}

    matrix = pd.DataFrame(overlap)
    matrix.to_csv(output / "overlap.csv", index_label="corpus")


def score_reference(reference, reference_counts, targets, totals, gold):
    reference_total = totals[reference]

    for target, target_counts in targets.items():
        if target == reference:
            continue

        rankings = rank_contrasts(
            target_counts, totals[target], reference_counts, reference_total
        )
        gold_terms = gold[target]

        for method, ranking in rankings.items():
            cutoff = THRESHOLDS[method]
            above_cutoff = ranking > cutoff
            selected = set(ranking.index[above_cutoff])

            yield from evaluate(
                target, reference, method, ranking, cutoff, selected, gold_terms
            )


def evaluate_corpora(domains, output):
    gold = {domain: load_gold(domain) for domain in ACTER}
    write_overlap(gold, output)

    totals = {domain: load_total(domain) for domain in domains}
    targets = {domain: load_counts(domain) for domain in ACTER}

    rows = []
    for domain in ACTER:
        rows.extend(baselines(domain, gold[domain]))

    summary = []
    for reference in domains:
        if reference in targets:
            counts = targets[reference]
        else:
            counts = load_counts(reference)

        corpus = {
            "corpus": reference,
            "tokens": totals[reference],
            "candidates": len(counts),
        }
        for label, terms in gold.get(reference, {}).items():
            corpus[label] = len(terms)
        summary.append(corpus)

        rows.extend(score_reference(reference, counts, targets, totals, gold))
        del counts

    corpora = pd.DataFrame(summary).convert_dtypes()
    corpora.to_csv(output / "corpora.csv", index=False)

    scores = pd.DataFrame(rows)
    scores = scores.sort_values(["target", "reference", "method", "view"])
    scores.to_csv(output / "scores.csv", index=False)


def prepare_missing(domains, workers):
    for domain in domains:
        if is_prepared(domain):
            continue

        print(f"Preparing {domain}", flush=True)
        prepare(domain, workers, gpu=False)


def run_quality(skip_wikitext_103, workers):
    domains = fetch_corpora(skip_wikitext_103=skip_wikitext_103)
    run_folder = "small" if skip_wikitext_103 else "latest"
    output = RESULTS / "quality" / run_folder
    output.mkdir(parents=True, exist_ok=True)

    prepare_missing(domains, workers)
    evaluate_corpora(domains, output)

    print(f"Wrote {output}/")
