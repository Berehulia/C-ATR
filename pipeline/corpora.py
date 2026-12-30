import csv
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

from pyarrow.parquet import ParquetFile

DATA = Path(__file__).resolve().parents[1] / "data"
DOWNLOADS = DATA / "downloads"
TEXTS = DATA / "texts"
ANNOTATIONS = DATA / "annotations"
PREPARED = DATA / "prepared"

ACTER = {
    "corruption": "corp",
    "equitation": "equi",
    "heart-failure": "htfl",
    "wind-energy": "wind",
}
ACTER_REVISION = "f05b09e985cad37eeaa8daa8b3f383197aa5324e"
GOLD_CATEGORIES = {
    "Specific_Term": "specific",
    "Common_Term": "common",
    "OOD_Term": "ood",
}

WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKI_REPOSITORY = "https://huggingface.co/datasets/Salesforce/wikitext"
WIKITEXT = {
    "wikitext2": ["e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"],
    "wikitext103": [
        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
        "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
    ],
}


def download(url, name, checksum):
    path = DOWNLOADS / name
    if not path.exists():
        print(f"Downloading {name}", flush=True)
        temporary = path.with_suffix(".part")

        with urlopen(url, timeout=120) as source, temporary.open("wb") as output:
            copyfileobj(source, output)
        temporary.replace(path)

    with path.open("rb") as source:
        actual = file_digest(source, "sha256").hexdigest()

    if actual != checksum:
        raise ValueError(f"Checksum mismatch for {path}. Remove this file and retry.")

    return path


def join_acter_texts(archive, root):
    prefix = f"{root}/texts/"
    paths = [
        name
        for name in archive.namelist()
        if name.startswith(prefix) and name.endswith(".txt")
    ]

    texts = []
    for name in sorted(paths):
        text = archive.read(name).decode()
        text = text.replace("\r\n", "\n")
        texts.append(text.rstrip("\n"))

    return "\n\n".join(texts) + "\n"


def build_acter():
    archive = download(
        f"https://codeload.github.com/AylaRT/ACTER/zip/{ACTER_REVISION}",
        "acter.zip",
        "a5852de72e1c5a1f346ab80673f50173b8f5478d28109ce3b906d816d10ac238",
    )

    with ZipFile(archive) as source:
        for domain, code in ACTER.items():
            root = f"ACTER-{ACTER_REVISION}/en/{code}/annotated"

            combined = join_acter_texts(source, root)
            (TEXTS / f"{domain}.txt").write_text(combined, encoding="utf-8")

            terms = f"{root}/annotations/unique_annotation_lists/{code}_en_terms.tsv"
            (ANNOTATIONS / f"{domain}.tsv").write_bytes(source.read(terms))


def build_wikitext(domain):
    path = TEXTS / f"{domain}.txt"
    if path.exists():
        return

    size = domain.removeprefix("wikitext")
    base = f"{WIKI_REPOSITORY}/resolve/{WIKI_REVISION}/wikitext-{size}-raw-v1"
    checksums = WIKITEXT[domain]
    temporary = path.with_suffix(".part")
    separator = ""

    with temporary.open("w", encoding="utf-8") as output:
        for index, checksum in enumerate(checksums):
            name = f"train-{index:05d}-of-{len(checksums):05d}.parquet"
            shard = download(f"{base}/{name}", name, checksum)
            batches = ParquetFile(shard).iter_batches(columns=["text"])

            for batch in batches:
                texts = batch.column("text").to_pylist()
                output.write(separator + "\n".join(texts))
                separator = "\n"

    temporary.replace(path)


def fetch_corpora(*, skip_wikitext_103):
    for folder in (DOWNLOADS, TEXTS, ANNOTATIONS):
        folder.mkdir(parents=True, exist_ok=True)

    build_acter()

    references = ["wikitext2"] if skip_wikitext_103 else list(WIKITEXT)
    for reference in references:
        build_wikitext(reference)

    return list(ACTER) + references


def load_gold(domain):
    path = ANNOTATIONS / f"{domain}.tsv"
    with path.open(encoding="utf-8") as source:
        labels = dict(csv.reader(source, delimiter="\t"))

    gold = {"all": set(labels), "specific": set(), "common": set(), "ood": set()}
    for term, label in labels.items():
        category = GOLD_CATEGORIES.get(label)
        if category is not None:
            gold[category].add(term)

    return gold
