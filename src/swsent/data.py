"""Download and load the AfriSenti (SemEval-2023 Task 12) sentiment data.

AfriSenti covers 14 African languages. Swahili (`swa`) is the default, but any
language code in the official repo works, e.g. `amh`, `hau`, `kin`, `yor`, `pcm`.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

BASE_URL = (
    "https://raw.githubusercontent.com/afrisenti-semeval/"
    "afrisent-semeval-2023/main/data/{lang}/{split}.tsv"
)
SPLITS = ("train", "dev", "test")
LABELS = ("negative", "neutral", "positive")
RAW_DIR = Path("data/raw")


def download(lang: str = "swa", out_dir: Path = RAW_DIR, force: bool = False) -> list[Path]:
    """Fetch train/dev/test TSVs for one language. Skips files already on disk."""
    target = out_dir / lang
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for split in SPLITS:
        path = target / f"{split}.tsv"
        if force or not path.exists():
            url = BASE_URL.format(lang=lang, split=split)
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


def load_split(split: str, lang: str = "swa", data_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split as a DataFrame with columns `text` and `label`."""
    df = pd.read_csv(data_dir / lang / f"{split}.tsv", sep="\t", quoting=3)
    df = df.rename(columns={"tweet": "text"})
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df = df[df["label"].isin(LABELS)].reset_index(drop=True)[["text", "label"]]
    from .validate import validate_split
    return validate_split(df, split)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", default="swa")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for path in download(args.lang, force=args.force):
        df = pd.read_csv(path, sep="\t", quoting=3)
        print(f"{path}: {len(df):,} rows")


if __name__ == "__main__":
    main()
