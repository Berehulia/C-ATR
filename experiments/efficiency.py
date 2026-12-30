from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median
from time import perf_counter

import pandas as pd

from experiments import RESULTS
from pipeline.corpora import ACTER, PREPARED, fetch_corpora
from pipeline.preparation import (
    CANDIDATE_FILE,
    TOKEN_FILE,
    load_counts,
    load_total,
    prepare,
)
from pipeline.scoring import rank_contrasts

PREPARATIONS = 3
REPETITIONS = 7


def measure_preparation(domain, gpu):
    from resource import RUSAGE_SELF, getrusage

    start = perf_counter()
    tokens, candidates = prepare(domain, workers=1, gpu=gpu)
    elapsed = perf_counter() - start

    peak = getrusage(RUSAGE_SELF).ru_maxrss / 2**20
    return tokens, candidates, elapsed, peak


def benchmark_preparation(domain, gpu):
    times = []
    peaks = []
    context = get_context("spawn")

    for run in range(PREPARATIONS):
        print(f"Preparing {domain} ({run + 1}/{PREPARATIONS})", flush=True)
        with ProcessPoolExecutor(1, mp_context=context) as pool:
            measurement = pool.submit(measure_preparation, domain, gpu)
            tokens, candidates, elapsed, peak = measurement.result()

        times.append(elapsed)
        peaks.append(peak)

    folder = PREPARED / domain
    token_bytes = (folder / TOKEN_FILE).stat().st_size
    candidate_bytes = (folder / CANDIDATE_FILE).stat().st_size

    return {
        "corpus": domain,
        "tokens": tokens,
        "candidates": candidates,
        "prepare_s": median(times),
        "min_s": min(times),
        "max_s": max(times),
        "storage_mib": (token_bytes + candidate_bytes) / 2**20,
        "peak_rss_gib": median(peaks),
    }


def benchmark_preparations(domains, gpu):
    measurements = [benchmark_preparation(domain, gpu) for domain in domains]
    preparation = pd.DataFrame(measurements).set_index("corpus")

    for column in ("prepare_s", "peak_rss_gib"):
        baseline = preparation.loc["corruption", column]
        preparation[f"{column}_ratio"] = preparation[column] / baseline

    return preparation


def time_reference_load(reference):
    durations = []
    for run in range(PREPARATIONS):
        start = perf_counter()
        counts = load_counts(reference)
        durations.append(perf_counter() - start)
        if run + 1 < PREPARATIONS:
            del counts

    return counts, median(durations)


def time_scoring(target_counts, target_total, reference_counts, reference_total):
    durations = []
    for _ in range(REPETITIONS):
        start = perf_counter()
        rankings = rank_contrasts(
            target_counts, target_total, reference_counts, reference_total
        )
        durations.append(perf_counter() - start)
        del rankings

    return median(durations)


def benchmark_pairs(domains, preparation):
    targets = {domain: load_counts(domain) for domain in ACTER}
    totals = {domain: load_total(domain) for domain in domains}
    rows = []

    for reference in domains:
        reference_counts, load_time = time_reference_load(reference)
        reference_total = totals[reference]
        reference_time = preparation.loc[reference, "prepare_s"]
        group = "acter" if reference in ACTER else reference

        for target, target_counts in targets.items():
            if target == reference:
                continue

            scoring_time = time_scoring(
                target_counts, totals[target], reference_counts, reference_total
            )

            rows.append(
                {
                    "target": target,
                    "reference": reference,
                    "group": group,
                    "target_s": preparation.loc[target, "prepare_s"],
                    "reference_s": reference_time,
                    "load_s": load_time,
                    "score_sort_s": scoring_time,
                }
            )
        del reference_counts

    pairs = pd.DataFrame(rows)
    pairs["reuse_s"] = pairs.load_s + pairs.score_sort_s
    pairs["first_s"] = pairs.target_s + pairs.reference_s + pairs.reuse_s
    return pairs


def run_benchmark(skip_wikitext_103, gpu):
    domains = fetch_corpora(skip_wikitext_103=skip_wikitext_103)
    size = "small" if skip_wikitext_103 else "full"
    device = "gpu" if gpu else "cpu"
    output = RESULTS / "efficiency" / size / device
    output.mkdir(parents=True, exist_ok=True)

    preparation = benchmark_preparations(domains, gpu)
    preparation.to_csv(output / "preparation.csv")

    pairs = benchmark_pairs(domains, preparation)
    pairs.to_csv(output / "pairs.csv", index=False)

    costs = pairs.groupby("group", sort=False).mean(numeric_only=True)
    costs["first_ratio"] = costs.first_s / costs.loc["acter", "first_s"]
    costs.to_csv(output / "costs.csv")

    print(f"Wrote {output}/")
