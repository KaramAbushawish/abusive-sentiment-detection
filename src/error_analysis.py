"""Prepare the manual error analysis.

For a predictions file it writes the false positives (predicted OFF, really NOT)
and false negatives (predicted NOT, really OFF) with simple automatic flags,
plus an empty `category` column for you to fill in by hand
(e.g. sarcasm, non-abusive swearing, missing context, annotation error).

Run:  python -m src.error_analysis                       (picks the best model available)
      python -m src.error_analysis --pred results/predictions/<file>.csv
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import pandas as pd

from src.data import ROOT, turkish_lower

RESULTS = ROOT / "results"
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

# Short, common lists - only used to flag tweets for the manual review.
PROFANITY = {
    "en": r"\b(f+u+c+k\w*|sh+i+t\w*|bitch\w*|ass(hole)?s?|damn\w*|crap\w*|hell|wtf|stfu|bastard\w*|dick\w*|piss\w*|idiot\w*|stupid\w*|dumb\w*)\b",
    "tr": r"\b(amk|aq|amq|amına|amina|siktir\w*|sik\w*|orospu\w*|piç\w*|göt\w*|yarrak\w*|lan|salak\w*|aptal\w*|gerizekal\w*|mal|ibne\w*|şerefsiz\w*|kahrol\w*)\b",
}
SARCASM_HINTS = r"(🙄|😂|🤣|😏|🙃|\byeah right\b|\bsure\b|\boh really\b|\bhelal\b|\baferin\b|\bbravo\b|\?!|!\?)"


def pick_default() -> list[Path]:
    preds = RESULTS / "predictions"
    picks = []
    for lang in ("en", "tr"):
        cand = sorted(preds.glob(f"xlm-roberta-base__train-{lang}__seed1__test-{lang}.csv"))
        cand = cand or sorted(preds.glob(f"baseline_{lang}_LinearSVM.csv"))
        picks += cand[:1]
    return picks


def analyse(path: Path) -> None:
    lang = "tr" if re.search(r"(_tr_|test-tr)", path.name) else "en"
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    low = df["text"].map(turkish_lower if lang == "tr" else str.lower)
    df["has_profanity"] = low.str.contains(PROFANITY[lang], regex=True)
    df["sarcasm_hint"] = df["text"].str.contains(SARCASM_HINTS, regex=True, case=False)
    df["n_words"] = df["text"].str.split().str.len()

    fp = df[(df["pred"] == 1) & (df["label"] == 0)].copy()
    fn = df[(df["pred"] == 0) & (df["label"] == 1)].copy()
    out_dir = RESULTS / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    for name, part in (("false_positives", fp), ("false_negatives", fn)):
        part = part.assign(category="")
        part.to_csv(out_dir / f"{stem}__{name}.csv", index=False)

    correct = df[df["pred"] == df["label"]]
    print(f"\n== {path.name}  ({lang.upper()}, {len(df)} test tweets)")
    print(f"false positives: {len(fp)} | false negatives: {len(fn)}")
    print(f"profanity in FP: {fp['has_profanity'].mean():.0%}  (in correct NOT: "
          f"{correct[correct['label'] == 0]['has_profanity'].mean():.0%})  -> swearing that is not abusive")
    print(f"profanity in FN: {fn['has_profanity'].mean():.0%}  (in correct OFF: "
          f"{correct[correct['label'] == 1]['has_profanity'].mean():.0%})  -> offence without swear words")
    print(f"sarcasm hint in errors: {pd.concat([fp, fn])['sarcasm_hint'].mean():.0%}  "
          f"(in correct: {correct['sarcasm_hint'].mean():.0%})")
    print(f"avg words - errors: {pd.concat([fp, fn])['n_words'].mean():.1f}, correct: {correct['n_words'].mean():.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="*", type=Path)
    args = ap.parse_args()
    for path in args.pred or pick_default():
        analyse(path)


if __name__ == "__main__":
    main()
