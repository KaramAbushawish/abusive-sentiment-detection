"""Classical baselines: TF-IDF (word + character n-grams) with
Logistic Regression, Linear SVM and Naive Bayes.

For each language and each cleaning level (raw / light / full) we:
  1. fit the TF-IDF features on the training split,
  2. pick the regularisation value with the best macro F1 on the validation split,
  3. report precision, recall, macro F1 on the official test split.

Run:  python -m src.baselines
Outputs: results/baselines.csv, results/figures/cm_baseline_*.png,
         results/predictions/baseline_*.csv, models/baseline_{en,tr}.joblib
"""
from __future__ import annotations

import time

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import LANGS, ROOT, SEED, load_split
from src.features import TextCleaner, make_features
from src.metrics import plot_confusion, scores

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CLEANING_LEVELS = ("raw", "light", "full")

MODEL_GRID = {
    "LogisticRegression": (
        lambda c: LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEED),
        [0.5, 1, 2, 4, 8],
    ),
    "LinearSVM": (
        lambda c: LinearSVC(C=c, class_weight="balanced", random_state=SEED),
        [0.05, 0.1, 0.25, 0.5, 1],
    ),
    # Complement NB is the Naive Bayes variant designed for imbalanced text classes.
    "NaiveBayes": (lambda a: ComplementNB(alpha=a), [0.1, 0.3, 0.5, 1.0]),
}


def run() -> pd.DataFrame:
    rows = []
    best_per_lang = {}
    for lang in LANGS:
        data = {s: load_split(lang, s) for s in ("train", "val", "test")}
        for level in CLEANING_LEVELS:
            t0 = time.time()
            cleaner = TextCleaner(lang, level)
            feats = make_features()
            X_tr = feats.fit_transform(cleaner.transform(data["train"]["text"]))
            X_va = feats.transform(cleaner.transform(data["val"]["text"]))
            X_te = feats.transform(cleaner.transform(data["test"]["text"]))
            y_tr, y_va, y_te = (data[s]["label"].to_numpy() for s in ("train", "val", "test"))

            for name, (factory, grid) in MODEL_GRID.items():
                val_f1 = {}
                for value in grid:
                    clf = factory(value).fit(X_tr, y_tr)
                    val_f1[value] = f1_score(y_va, clf.predict(X_va), average="macro")
                best_value = max(val_f1, key=val_f1.get)
                clf = factory(best_value).fit(X_tr, y_tr)
                pred = clf.predict(X_te)
                row = {"lang": lang, "cleaning": level, "model": name, "best_param": best_value,
                       "val_macro_f1": round(val_f1[best_value], 4), **scores(y_te, pred)}
                rows.append(row)
                print(f"{lang} {level:5s} {name:18s} param={best_value:<5} val={row['val_macro_f1']:.4f} "
                      f"test macroF1={row['macro_f1']:.4f}")

                if level == "full":
                    out = data["test"][["id", "text", "label"]].copy()
                    out["pred"] = pred
                    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
                    out.to_csv(RESULTS / "predictions" / f"baseline_{lang}_{name}.csv", index=False)
                    plot_confusion(y_te, pred, f"{name} ({lang.upper()}, test)",
                                   RESULTS / "figures" / f"cm_baseline_{lang}_{name}.png")
                    if row["val_macro_f1"] > best_per_lang.get(lang, ({}, -1))[1]:
                        best_per_lang[lang] = ((name, best_value, factory), row["val_macro_f1"])
            print(f"   ({time.time() - t0:.0f}s)")

    # Save the best full-cleaning baseline per language (chosen on validation) for the demo.
    MODELS.mkdir(exist_ok=True)
    for lang, ((name, value, factory), _) in best_per_lang.items():
        train = load_split(lang, "train")
        pipe = Pipeline([("clean", TextCleaner(lang, "full")), ("tfidf", make_features()), ("clf", factory(value))])
        pipe.fit(train["text"].tolist(), train["label"].to_numpy())
        joblib.dump({"pipeline": pipe, "model": name, "param": value}, MODELS / f"baseline_{lang}.joblib", compress=3)
        print(f"saved models/baseline_{lang}.joblib ({name}, param={value})")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "baselines.csv", index=False)
    return df


if __name__ == "__main__":
    result = run()
    print()
    print(result.pivot_table(index=["lang", "model"], columns="cleaning", values="macro_f1")
          [list(CLEANING_LEVELS)].to_string())
