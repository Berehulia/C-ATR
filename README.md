# A Contrastive Method for Recognizing Domain-Specific Terms

Mykyta Berehulia, Victoria Kosa and Vadim Ermolayev

Reproduce the article's term recognition and efficiency experiments on four
English ACTER domains and WikiText.

The [results folder](results/) contains the latest quality and benchmark CSVs.

Run from the repository root with [uv](https://docs.astral.sh/uv/). The first run
downloads the dependencies, spaCy model and corpora. Use `--skip-wikitext-103`
for a smaller run.

## Recognition quality

```sh
uv run --locked python -m experiments quality
```

In `results/quality/`, `corpora.csv` reports token, candidate and annotation
counts. `overlap.csv` counts shared annotated terms between ACTER domains.
`scores.csv` reports precision, recall and F1 at rank and score cutoffs, plus
average precision. The `view=specific` rows use domain-specific annotations.

## Efficiency benchmark

The benchmark requires Linux. This command uses an NVIDIA GPU with CUDA 12.

```sh
uv run --locked --extra gpu python -m experiments benchmark --device cuda
```

In `results/efficiency/`, `preparation.csv` reports preparation time, disk use
and peak RAM by corpus. `pairs.csv` times reference loading, scoring and sorting
for each corpus pair. `costs.csv` averages comparison times by reference group.

The code uses the [MIT license](LICENSE). The datasets retain their original licenses.
[ACTER 1.5](https://github.com/AylaRT/ACTER/tree/f05b09e985cad37eeaa8daa8b3f383197aa5324e),
[WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3).
