import csv

from .candidates import collect_candidates, count_raw, order_candidates
from .corpora import PREPARED, TEXTS
from .tokenization import tokenize

TOKEN_FILE = "tokens.tsv"
CANDIDATE_FILE = "candidates.tsv"
TOTAL_FILE = "total.txt"


def write_tokens(domain, workers, gpu):
    source = TEXTS / f"{domain}.txt"
    tokens = tokenize(source, workers, gpu)

    path = PREPARED / domain / TOKEN_FILE
    total = 0
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        for token in tokens:
            writer.writerow(token)
            total += 1

    return total


def read_tokens(domain):
    path = PREPARED / domain / TOKEN_FILE
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.reader(source, delimiter="\t")


def write_candidates(domain):
    candidates = collect_candidates(read_tokens(domain))
    count_raw(read_tokens(domain), candidates)
    terms = order_candidates(candidates)

    path = PREPARED / domain / CANDIDATE_FILE
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        for term in terms:
            candidate = candidates[term]
            forms = candidate.render_forms()
            writer.writerow((term, candidate.count, candidate.raw, forms))

    return len(candidates)


def prepare(domain, workers, gpu):
    folder = PREPARED / domain
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / TOTAL_FILE
    marker.unlink(missing_ok=True)

    token_count = write_tokens(domain, workers, gpu)
    candidate_count = write_candidates(domain)

    marker.write_text(str(token_count), encoding="utf-8")
    return token_count, candidate_count


def is_prepared(domain):
    folder = PREPARED / domain
    required = (TOKEN_FILE, CANDIDATE_FILE, TOTAL_FILE)
    return all((folder / name).exists() for name in required)


def load_counts(domain, *, raw=False):
    path = PREPARED / domain / CANDIDATE_FILE
    counts = {}

    with path.open(encoding="utf-8", newline="") as source:
        for term, count, raw_count, _ in csv.reader(source, delimiter="\t"):
            counts[term] = int(raw_count if raw else count)

    return counts


def load_total(domain):
    path = PREPARED / domain / TOTAL_FILE
    return int(path.read_text(encoding="utf-8"))
