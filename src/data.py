"""Load the English (OLID) and Turkish (OffensEval 2020) datasets with their
official train/test splits, carve out a stratified 10% validation set, and
provide the text-cleaning functions used by every model.

Run once:  python -m src.data
It writes data/processed/{en,tr}_{train,val,test}.csv and prints dataset stats.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
LANGS = ("en", "tr")
SPLITS = ("train", "val", "test")
SEED = 42
LABEL2ID = {"NOT": 0, "OFF": 1}
ID2LABEL = {0: "NOT", 1: "OFF"}


# ---------------------------------------------------------------- loading
def _read_tsv_plain(path: Path) -> pd.DataFrame:
    """Read a TSV line by line, splitting on tabs, with no quote handling.

    The Turkish files have no quoting (see data/raw/tr/README.txt), so a normal
    CSV reader would break on tweets that contain quote characters.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows = [line.split("\t") for line in lines[1:] if line.strip()]
    bad = [r for r in rows if len(r) != len(header)]
    if bad:
        raise ValueError(f"{path.name}: {len(bad)} malformed lines")
    return pd.DataFrame(rows, columns=header)


def load_raw(lang: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) with columns id, text, label (0 = NOT, 1 = OFF)."""
    if lang == "en":
        train = _read_tsv_plain(RAW / "en" / "olid-training-v1.0.tsv")
        train = train.rename(columns={"tweet": "text", "subtask_a": "label"})
        test = _read_tsv_plain(RAW / "en" / "testset-levela.tsv").rename(columns={"tweet": "text"})
        gold = pd.read_csv(RAW / "en" / "labels-levela.csv", header=None, names=["id", "label"], dtype=str)
    elif lang == "tr":
        train = _read_tsv_plain(RAW / "tr" / "offenseval-tr-training-v1.tsv")
        train = train.rename(columns={"tweet": "text", "subtask_a": "label"})
        test = _read_tsv_plain(RAW / "tr" / "offenseval-tr-testset-v1.tsv").rename(columns={"tweet": "text"})
        gold = pd.read_csv(RAW / "tr" / "offenseval-tr-labela-v1.tsv", header=None, names=["id", "label"], dtype=str)
    else:
        raise ValueError(lang)

    # The English labels file has a header row ("id,label"); drop it if present.
    gold = gold[gold["id"] != "id"]
    test = test.merge(gold, on="id", how="left", validate="one_to_one")
    if test["label"].isna().any():
        raise ValueError(f"{lang}: {test['label'].isna().sum()} test tweets without a gold label")

    out = []
    for df in (train, test):
        df = df[["id", "text", "label"]].copy()
        df["label"] = df["label"].str.strip().map(LABEL2ID)
        if df["label"].isna().any():
            raise ValueError(f"{lang}: unknown label values")
        df["label"] = df["label"].astype(int)
        out.append(df.reset_index(drop=True))
    return out[0], out[1]


def build_splits(lang: str) -> dict[str, pd.DataFrame]:
    train_full, test = load_raw(lang)
    train, val = train_test_split(
        train_full, test_size=0.10, stratify=train_full["label"], random_state=SEED
    )
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test}


def load_split(lang: str, split: str) -> pd.DataFrame:
    """Load a processed split (run `python -m src.data` first)."""
    path = PROCESSED / f"{lang}_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m src.data` first")
    return pd.read_csv(path, dtype={"id": str, "text": str, "label": int}, keep_default_na=False)


# ---------------------------------------------------------------- cleaning
_MENTION = re.compile(r"(?:@\w+\s*)+")
_URL = re.compile(r"\bURL\b|https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HASHTAG = re.compile(r"#(\w+)")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")


def turkish_lower(text: str) -> str:
    """Lowercase that is correct for Turkish dotted / dotless i."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def light_clean(text: str) -> str:
    """Minimal normalisation for transformers: unify mentions and links only."""
    text = _MENTION.sub("@user ", text)
    text = _URL.sub("http", text)
    return _SPACES.sub(" ", text).strip()


def full_clean(text: str, lang: str) -> str:
    """Normalisation for the TF-IDF baselines.

    - all @mentions become one token "@user" (OLID and the Turkish set are already anonymised)
    - links become "url"
    - '#' is removed but the hashtag word is kept
    - letters repeated 3+ times are cut to 2 ("çoook" -> "çook", "sooo" -> "soo")
    - language-aware lowercasing (Turkish I/ı, İ/i)
    Emojis are kept: the character n-grams use them as features.
    """
    text = _MENTION.sub(" @user ", text)
    text = _URL.sub(" url ", text)
    text = _HASHTAG.sub(r"\1", text)
    text = _REPEAT.sub(r"\1\1", text)
    text = turkish_lower(text) if lang == "tr" else text.lower()
    return _SPACES.sub(" ", text).strip()


# ---------------------------------------------------------------- main
def describe(splits: dict[str, pd.DataFrame], lang: str) -> pd.DataFrame:
    rows = []
    for name, df in splits.items():
        n_off = int(df["label"].sum())
        rows.append({
            "lang": lang, "split": name, "tweets": len(df), "offensive": n_off,
            "not_offensive": len(df) - n_off, "offensive_%": round(100 * n_off / len(df), 1),
            "avg_words": round(df["text"].str.split().str.len().mean(), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    stats = []
    for lang in LANGS:
        splits = build_splits(lang)
        for name, df in splits.items():
            df.to_csv(PROCESSED / f"{lang}_{name}.csv", index=False)
        stats.append(describe(splits, lang))
    stats = pd.concat(stats, ignore_index=True)
    (ROOT / "results").mkdir(exist_ok=True)
    stats.to_csv(ROOT / "results" / "dataset_stats.csv", index=False)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
