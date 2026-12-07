"""Collect every result into tables and a chart for the report.

Run:  python -m src.summarize            (after baselines and/or Colab runs)
Writes results/summary.md and results/figures/model_comparison.png
"""
from __future__ import annotations

import json

import pandas as pd

from src.data import ROOT

RESULTS = ROOT / "results"


def load_transformer_runs() -> pd.DataFrame:
    rows = []
    for path in sorted((RESULTS / "transformers").glob("*.json")):
        r = json.loads(path.read_text())
        cfg = r["config"]
        for test_lang, s in r["test"].items():
            rows.append({
                "model": cfg["model"].rstrip("/").split("/")[-1],
                "train": "+".join(cfg["train_langs"]),
                "seed": cfg["seed"],
                "test": test_lang,
                **s,
            })
    return pd.DataFrame(rows)


def fmt(series: pd.Series) -> str:
    series = series.dropna()
    if series.empty:
        return "–"
    if len(series) == 1:
        return f"{series.iloc[0]:.3f}"
    return f"{series.mean():.3f} ± {series.std(ddof=0):.3f}"


def main() -> None:
    lines = ["# Results summary", "",
             "Main metric: **macro F1** on the official test sets. "
             "Transformer scores are mean ± std over 3 seeds.", ""]
    main_rows = []

    base = pd.read_csv(RESULTS / "baselines.csv") if (RESULTS / "baselines.csv").exists() else None
    if base is not None:
        full = base[base["cleaning"] == "full"]
        for _, r in full.iterrows():
            main_rows.append({"Model": f"TF-IDF + {r['model']}", "Trained on": r["lang"].upper(),
                              "Test": r["lang"].upper(), "Macro F1": f"{r['macro_f1']:.3f}",
                              "Precision": f"{r['macro_precision']:.3f}", "Recall": f"{r['macro_recall']:.3f}",
                              "_f1": r["macro_f1"]})

    runs = load_transformer_runs()
    if not runs.empty:
        in_lang = runs[runs.apply(lambda r: r["test"] in r["train"].split("+"), axis=1)]
        for (model, train, test), g in in_lang.groupby(["model", "train", "test"]):
            main_rows.append({"Model": model, "Trained on": train.upper(), "Test": test.upper(),
                              "Macro F1": fmt(g["macro_f1"]), "Precision": fmt(g["macro_precision"]),
                              "Recall": fmt(g["macro_recall"]), "_f1": g["macro_f1"].mean()})

    if main_rows:
        table = pd.DataFrame(main_rows).sort_values(["Test", "_f1"], ascending=[True, False])
        lines += ["## 1. Model comparison (same-language test)", "",
                  table.drop(columns="_f1").to_markdown(index=False), ""]
        plot(table)

    if not runs.empty:
        xlmr = runs[runs["model"] == "xlm-roberta-base"]
        if not xlmr.empty:
            matrix = xlmr.groupby(["train", "test"])["macro_f1"].apply(fmt).unstack("test")
            matrix.index = [f"train {i.upper()}" for i in matrix.index]
            matrix.columns = [f"test {c.upper()}" for c in matrix.columns]
            lines += ["## 2. Cross-lingual transfer (XLM-RoBERTa, macro F1)", "",
                      "Off-diagonal cells = the model never saw a labelled tweet in the test language.", "",
                      matrix.to_markdown(), ""]
        seeds = runs.groupby(["model", "train"])["seed"].nunique()
        lines += [f"_Runs found: {len(runs) // 2} ({', '.join(f'{m} {t}: {n} seeds' for (m, t), n in seeds.items())})_", ""]

    if base is not None:
        abl = base.pivot_table(index=["lang", "model"], columns="cleaning", values="macro_f1")[["raw", "light", "full"]]
        abl["full - raw"] = abl["full"] - abl["raw"]
        lines += ["## 3. Effect of text cleaning (TF-IDF baselines, test macro F1)", "",
                  "raw = no preprocessing; light = unify @mentions and links; "
                  "full = light + hashtags, repeated letters, language-aware lowercasing.", "",
                  abl.round(4).to_markdown(), ""]

    (RESULTS / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def plot(table: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150, sharex=True)
    for ax, test in zip(axes, ["EN", "TR"]):
        t = table[table["Test"] == test].sort_values("_f1")
        labels = [f"{m} ({tr})" for m, tr in zip(t["Model"], t["Trained on"])]
        colors = ["#2B5BA8" if not m.startswith("TF-IDF") else "#9AA8C4" for m in t["Model"]]
        ax.barh(labels, t["_f1"], color=colors)
        for y, v in enumerate(t["_f1"]):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8)
        ax.set_title(f"Test: {'English (OLID)' if test == 'EN' else 'Turkish'}")
        ax.set_xlim(0.5, 1.0)
        ax.set_xlabel("Macro F1")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / "model_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
