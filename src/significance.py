"""Paired bootstrap significance tests on the test sets.

For a pair of systems A and B tested on the same tweets, we resample the test set with
replacement 10,000 times. In each resample both systems are scored on the same tweets;
for transformers the score is the mean macro F1 of their 3 seeds, so the test covers both
test-set sampling and seed variance. We report the observed difference, a 95% confidence
interval, and a two-sided p-value (how often the sign of the difference flips).

Run:  python -m src.significance
Writes results/significance.csv and results/significance.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import ROOT

RESULTS = ROOT / "results"
PRED = RESULTS / "predictions"
N_BOOT = 10_000
SEED = 0

# (label, test language, file pattern(s) of system A, of system B)
XLMR = "xlm-roberta-base__train-{train}__seed{s}__test-{test}.csv"
DIST = "distilbert-base-uncased__train-en__seed{s}__test-en.csv"
SEEDS = (1, 2, 3)


def seeds(pattern: str, **kw) -> list[str]:
    return [pattern.format(s=s, **kw) for s in SEEDS]


COMPARISONS = [
    ("EN: XLM-R (EN) vs best TF-IDF (Naive Bayes)", "en",
     seeds(XLMR, train="en", test="en"), ["baseline_en_NaiveBayes.csv"]),
    ("EN: DistilBERT vs XLM-R (EN)", "en", seeds(DIST), seeds(XLMR, train="en", test="en")),
    ("EN: XLM-R (EN) vs XLM-R (EN+TR)", "en",
     seeds(XLMR, train="en", test="en"), seeds(XLMR, train="en+tr", test="en")),
    ("TR: XLM-R (TR) vs best TF-IDF (Log. Regression)", "tr",
     seeds(XLMR, train="tr", test="tr"), ["baseline_tr_LogisticRegression.csv"]),
    ("TR: XLM-R (EN+TR) vs XLM-R (TR)", "tr",
     seeds(XLMR, train="en+tr", test="tr"), seeds(XLMR, train="tr", test="tr")),
    ("TR: XLM-R (TR) vs zero-shot XLM-R (EN)", "tr",
     seeds(XLMR, train="tr", test="tr"), seeds(XLMR, train="en", test="tr")),
]


def load(files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, preds[n_systems, n_tweets]) aligned on tweet id."""
    frames = [pd.read_csv(PRED / f, dtype={"id": str}, keep_default_na=False).set_index("id") for f in files]
    ids = frames[0].index
    for f in frames[1:]:
        assert f.index.equals(ids), "prediction files are not aligned"
    return frames[0]["label"].to_numpy(), np.stack([f.loc[ids, "pred"].to_numpy() for f in frames])


def macro_f1_boot(y: np.ndarray, preds: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean (over systems) macro F1 for every bootstrap sample. idx: [B, n]."""
    yb = y[idx]  # [B, n]
    out = np.zeros(idx.shape[0])
    for p in preds:
        pb = p[idx]
        f1s = []
        for cls in (0, 1):
            tp = ((pb == cls) & (yb == cls)).sum(1)
            fp = ((pb == cls) & (yb != cls)).sum(1)
            fn = ((pb != cls) & (yb == cls)).sum(1)
            denom = 2 * tp + fp + fn
            f1s.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
        out += (f1s[0] + f1s[1]) / 2
    return out / len(preds)


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = []
    for label, lang, files_a, files_b in COMPARISONS:
        y, pa = load(files_a)
        y2, pb = load(files_b)
        assert (y == y2).all()
        n = len(y)
        full = np.arange(n)[None, :]
        obs = macro_f1_boot(y, pa, full)[0] - macro_f1_boot(y, pb, full)[0]
        diffs = []
        for _ in range(N_BOOT // 1000):  # chunks keep memory small
            idx = rng.integers(0, n, size=(1000, n))
            diffs.append(macro_f1_boot(y, pa, idx) - macro_f1_boot(y, pb, idx))
        diffs = np.concatenate(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        rows.append({"comparison": label, "test_tweets": n, "diff_macro_f1": round(obs, 4),
                     "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "p_value": round(p, 4),
                     "significant_0.05": bool(p < 0.05)})
        print(f"{label:52s} diff {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "significance.csv", index=False)
    md = df.assign(**{"95% CI": [f"[{a:+.3f}, {b:+.3f}]" for a, b in zip(df.ci95_low, df.ci95_high)],
                      "Δ macro F1": [f"{d:+.3f}" for d in df.diff_macro_f1],
                      "p": [("< 0.001" if v < 0.001 else f"{v:.3f}") for v in df.p_value],
                      "Significant?": ["yes" if s else "no" for s in df["significant_0.05"]]})
    md = md[["comparison", "Δ macro F1", "95% CI", "p", "Significant?"]]
    (RESULTS / "significance.md").write_text(
        "## Paired bootstrap tests (10,000 resamples, seeds averaged, two-sided)\n\n"
        "Δ = first system minus second system.\n\n" + md.to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main()
