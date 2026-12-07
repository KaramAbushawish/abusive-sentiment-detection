"""Recover run results from a finished Kaggle/Colab notebook's printed log.

Used when only the executed notebook is available (not results_part2.zip): it writes
results/transformers/<run>.json with the validation history and the test macro F1 that
train_transformer.py printed. Precision/recall and predictions are not in the log, so
those files are marked "source": "notebook_log" and are replaced as soon as the real
JSONs are copied in. Existing real result files are never overwritten.

Run:  python -m src.import_kaggle_log path/to/executed_notebook.ipynb
"""
from __future__ import annotations

import json
import re
import sys

from src.data import ROOT

OUT = ROOT / "results" / "transformers"
RUN = re.compile(r"^=== (\S+?)__train-(\S+?)__seed(\d+)")
EPOCH = re.compile(r"epoch (\d+): train loss ([\d.]+)\s+val macro F1 ([\d.]+)")
TEST = re.compile(r"TEST (\w+): macro F1 ([\d.]+)")


def parse(text: str) -> list[dict]:
    runs, cur = [], None
    for line in text.splitlines():
        if m := RUN.search(line.strip()):
            cur = {"model": m.group(1), "train_langs": m.group(2).split("+"), "seed": int(m.group(3)),
                   "history": [], "test": {}}
            runs.append(cur)
        elif cur and (m := EPOCH.search(line)):
            cur["history"].append({"epoch": int(m.group(1)), "train_loss": float(m.group(2)),
                                   "val_macro_f1": float(m.group(3))})
        elif cur and (m := TEST.search(line)):
            cur["test"][m.group(1)] = {"macro_f1": float(m.group(2))}
    return [r for r in runs if len(r["test"]) == 2]


def main(path: str) -> None:
    nb = json.loads(open(path, encoding="utf-8").read())
    text = "\n".join("".join(o.get("text", [])) for c in nb["cells"] if c["cell_type"] == "code"
                     for o in c.get("outputs", []))
    OUT.mkdir(parents=True, exist_ok=True)
    for r in parse(text):
        name = f"{r['model']}__train-{'+'.join(r['train_langs'])}__seed{r['seed']}"
        target = OUT / f"{name}.json"
        if target.exists() and json.loads(target.read_text()).get("source") != "notebook_log":
            print(f"[keep] {name} (real result file already present)")
            continue
        model_id = r["model"] if "/" in r["model"] else r["model"]
        target.write_text(json.dumps({
            "source": "notebook_log",
            "config": {"model": model_id, "train_langs": r["train_langs"], "seed": r["seed"]},
            "best_val_macro_f1": max(h["val_macro_f1"] for h in r["history"]),
            "history": r["history"], "test": r["test"]}, indent=2))
        print(f"[log ] {name}: test en {r['test']['en']['macro_f1']:.4f}, tr {r['test']['tr']['macro_f1']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
