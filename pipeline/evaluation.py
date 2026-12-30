CUTOFFS = (100, 250, 500, 1000, 2000)


def compute_metrics(selected, gold):
    hits = len(selected & gold)
    return {
        "precision": hits / len(selected) if selected else 0.0,
        "recall": hits / len(gold),
        "f1": 2 * hits / (len(selected) + len(gold)),
    }


def average_precision(ranking, gold):
    hits = 0
    total = 0.0

    for rank, term in enumerate(ranking, 1):
        if term in gold:
            hits += 1
            total += hits / rank

    return total / len(gold)


def majority_cutoff(scores):
    half = sum(scores.values()) / 2
    total = 0.0

    for score in scores.values():
        total += score
        if total > half:
            return score

    return 0.0


def evaluate(target, reference, method, ranking, threshold, selected, gold):
    for view in ("specific", "all"):
        gold_terms = gold[view]

        row = {
            "target": target,
            "reference": reference,
            "method": method,
            "view": view,
            "ap": average_precision(ranking.index, gold_terms),
            "threshold": threshold,
        }
        row.update(compute_metrics(selected, gold_terms))

        for limit in CUTOFFS:
            top_terms = set(ranking.index[:limit])
            metrics = compute_metrics(top_terms, gold_terms)
            for metric, value in metrics.items():
                row[f"{metric}@{limit}"] = value

        yield row
