"""Fine-tune a transformer (DistilBERT / XLM-RoBERTa) for offensive vs not offensive.

One run = one model, one set of training languages, one seed. The model with the
best validation macro F1 (over epochs) is evaluated on BOTH test sets, so:
  train en -> test tr  is the English-to-Turkish zero-shot transfer,
  train tr -> test en  is the Turkish-to-English transfer,
  train en+tr          is joint multilingual training.

Examples (on a GPU, e.g. Google Colab):
  python -m src.train_transformer --model xlm-roberta-base --train-langs en tr --seed 1
  python -m src.train_transformer --plan proposal          # all 12 runs of the proposal

Results go to <out>/transformers/<run>.json and <out>/predictions/<run>__test-<lang>.csv.
Finished runs are skipped, so an interrupted Colab session can simply be restarted.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.data import ID2LABEL, LABEL2ID, LANGS, ROOT, light_clean, load_split
from src.metrics import scores

PLANS = {
    # The experiments promised in the proposal: 4 settings x 3 seeds = 12 runs.
    "proposal": [
        ("distilbert-base-uncased", ["en"]),
        ("xlm-roberta-base", ["en"]),
        ("xlm-roberta-base", ["tr"]),
        ("xlm-roberta-base", ["en", "tr"]),
    ],
    # The proposal split in two halves, for short GPU sessions (part1 + part2 = proposal).
    "part1": [
        ("distilbert-base-uncased", ["en"]),
        ("xlm-roberta-base", ["en"]),
    ],
    "part2": [
        ("xlm-roberta-base", ["tr"]),
        ("xlm-roberta-base", ["en", "tr"]),
    ],
    # Optional extra: a Turkish-only BERT for comparison with XLM-R on Turkish.
    "extra": [("dbmdz/bert-base-turkish-cased", ["tr"])],
}
SEEDS = (1, 2, 3)


@dataclass
class RunConfig:
    model: str
    train_langs: list[str]
    seed: int = 1
    epochs: int = 3
    lr: float = 2e-5
    batch_size: int = 32
    max_len: int = 128
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    class_weights: bool = True  # weighted loss for the imbalanced OFF class
    limit: int | None = None  # use only N examples per split (smoke tests)
    out: str = str(ROOT / "results")
    save_model_to: str | None = None
    name: str = field(init=False)

    def __post_init__(self):
        short = self.model.rstrip("/").split("/")[-1]
        self.name = f"{short}__train-{'+'.join(self.train_langs)}__seed{self.seed}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_frames(langs, split, limit):
    frames = []
    for lang in langs:
        df = load_split(lang, split)
        if limit:
            df = df.sample(n=min(limit, len(df)), random_state=0)
        df = df.assign(lang=lang)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


class Batches:
    """Tokenise once, then pad each batch only to its own longest tweet."""

    def __init__(self, tokenizer, df: pd.DataFrame, max_len: int):
        texts = [light_clean(t) for t in df["text"].tolist()]
        enc = tokenizer(texts, truncation=True, max_length=max_len)
        self.items = [
            {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(y)}
            for i, y in enumerate(df["label"].tolist())
        ]
        self.pad_id = tokenizer.pad_token_id

    def loader(self, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(self.items, batch_size=batch_size, shuffle=shuffle, generator=g, collate_fn=self.collate)

    def collate(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, : len(b["input_ids"])] = torch.tensor(b["input_ids"])
            mask[i, : len(b["attention_mask"])] = torch.tensor(b["attention_mask"])
        return {"input_ids": ids, "attention_mask": mask, "labels": torch.tensor([b["labels"] for b in batch])}


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, probs = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits.float()
        p = torch.softmax(logits, dim=-1)[:, 1]
        probs.append(p.cpu().numpy())
        preds.append((p >= 0.5).long().cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs)


def train_run(cfg: RunConfig) -> dict:
    out = Path(cfg.out)
    result_path = out / "transformers" / f"{cfg.name}.json"
    if result_path.exists():
        print(f"[skip] {cfg.name} already done")
        return json.loads(result_path.read_text())

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"\n=== {cfg.name}  (device: {device})")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    train_df = load_frames(cfg.train_langs, "train", cfg.limit)
    val_df = load_frames(cfg.train_langs, "val", cfg.limit)
    test_dfs = {lang: load_frames([lang], "test", cfg.limit) for lang in LANGS}

    train_b = Batches(tokenizer, train_df, cfg.max_len)
    val_b = Batches(tokenizer, val_df, cfg.max_len)
    test_b = {lang: Batches(tokenizer, df, cfg.max_len) for lang, df in test_dfs.items()}

    counts = np.bincount(train_df["label"], minlength=2)
    weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights if cfg.class_weights else None)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr)
    steps_per_epoch = math.ceil(len(train_b.items) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_b.loader(cfg.batch_size, True, seed=cfg.seed * 100 + epoch), 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} loss {running / step:.4f}")
        val_pred, _ = predict(model, val_b.loader(64, False), device)
        val = scores(val_df["label"], val_pred)
        history.append({"epoch": epoch, "train_loss": round(running / steps_per_epoch, 4), **{f"val_{k}": v for k, v in val.items()}})
        print(f"  epoch {epoch}: train loss {running / steps_per_epoch:.4f}  val macro F1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    result = {"config": asdict(cfg), "best_val_macro_f1": best_f1, "history": history, "test": {}}
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for lang, df in test_dfs.items():
        pred, prob = predict(model, test_b[lang].loader(64, False), device)
        result["test"][lang] = scores(df["label"], pred)
        df[["id", "text", "label"]].assign(pred=pred, prob_off=prob.round(4)).to_csv(
            out / "predictions" / f"{cfg.name}__test-{lang}.csv", index=False)
        print(f"  TEST {lang}: macro F1 {result['test'][lang]['macro_f1']:.4f}")

    if cfg.save_model_to:
        path = Path(cfg.save_model_to)
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        print(f"  saved model to {path}")

    result["minutes"] = round((time.time() - t0) / 60, 1)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2))
    del model, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=sorted(PLANS), help="run a whole set of experiments x seeds 1,2,3")
    ap.add_argument("--model", help="Hugging Face model id or local path")
    ap.add_argument("--train-langs", nargs="+", choices=LANGS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, help="examples per split, for quick smoke tests")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--save-model-to")
    ap.add_argument("--save-demo-model", help="with --plan: also save the EN+TR XLM-R model (seed 1) here")
    args = ap.parse_args()

    common = dict(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, max_len=args.max_len,
                  limit=args.limit, out=args.out)
    if args.plan:
        for model, langs in PLANS[args.plan]:
            for seed in SEEDS:
                is_demo = model == "xlm-roberta-base" and langs == ["en", "tr"] and seed == 1
                save = args.save_demo_model if is_demo else None
                train_run(RunConfig(model=model, train_langs=langs, seed=seed, save_model_to=save, **common))
    else:
        if not (args.model and args.train_langs):
            ap.error("give --plan, or both --model and --train-langs")
        train_run(RunConfig(model=args.model, train_langs=args.train_langs, seed=args.seed,
                            save_model_to=args.save_model_to, **common))


if __name__ == "__main__":
    main()
