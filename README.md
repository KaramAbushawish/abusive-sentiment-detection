# Abusive Sentiment Detection in Social Media Texts (English and Turkish)

Advanced Data Science project, Istanbul Medipol University, Fall 2026
**Karam Abushawish & Mohamad Derak**

Binary classification of tweets as **offensive (OFF)** or **not offensive (NOT)** in English and Turkish.
We compare classical TF-IDF models with fine-tuned transformers, and test whether training on one
language helps the other (cross-lingual transfer).

## Roadmap

| # | Step | Status | Where |
|---|---|---|---|
| 1 | Data: load official splits, 10% validation, cleaning | ✅ done | `src/data.py` |
| 2 | TF-IDF baselines: Logistic Regression, Linear SVM, Naive Bayes | ✅ done | `src/baselines.py` |
| 3 | Text-cleaning ablation (raw / light / full) | ✅ done | `src/baselines.py` |
| 4 | Transformers: DistilBERT (EN), XLM-RoBERTa (EN, TR), 3 seeds | ✅ done (Colab + Kaggle) | `notebooks/` |
| 5 | Cross-lingual: EN→TR, TR→EN, EN+TR joint | ✅ done | same notebooks |
| 6 | Results tables + chart | ✅ done | `results/summary.md` |
| 7 | Error analysis: automatic + manual (60 errors) + significance tests | ✅ done (manual categories: team to check) | `src/error_analysis.py`, `src/manual_review.py`, `src/significance.py` |
| 8 | Demo app | ✅ done (baseline); XLM-R needs the saved model | `app/app.py` |
| 9 | Final report and presentation | ⬜ | `reports/` |

## Data

| | English: OLID (Zampieri et al., 2019) | Turkish: Çöltekin (2020), OffensEval 2020 |
|---|---|---|
| Train / Val / Test | 11,916 / 1,324 / 860 | 28,580 / 3,176 / 3,528 |
| Total | 14,100 | 35,284 |
| Offensive (train) | 33.2% | 19.3% |

Official test sets are used as given; 10% of each training set (stratified, seed 42) is held out for
validation. Raw files are in `data/raw/`, processed splits in `data/processed/`.
The Turkish corpus is CC-BY; please cite both papers.

## Results (test macro F1; transformers: mean ± std over 3 seeds)

| Model | Trained on | English test | Turkish test |
|---|---|---|---|
| TF-IDF + Logistic Regression | same language | 0.725 | 0.768 |
| TF-IDF + Linear SVM | same language | 0.718 | 0.766 |
| TF-IDF + Naive Bayes (Complement) | same language | 0.730 | 0.759 |
| DistilBERT | EN | **0.794 ± 0.003** | 0.452 ± 0.003 |
| XLM-RoBERTa | EN | 0.788 ± 0.002 | 0.659 ± 0.005 *(zero-shot)* |
| XLM-RoBERTa | TR | 0.707 ± 0.011 *(zero-shot)* | 0.790 ± 0.003 |
| XLM-RoBERTa | EN + TR | 0.770 ± 0.013 | **0.795 ± 0.002** |

Main findings:
1. **Transformers beat the classical baselines** by about +6 points on English and +2–3 on Turkish.
   For reference, Çöltekin (2020) reports 0.773 on Turkish with a classical model.
2. **Cross-lingual transfer works partly.** XLM-R trained only on English reaches 0.659 on Turkish
   without seeing one Turkish label; an English-only model (DistilBERT) gets 0.452, near chance.
3. **Joint EN+TR training** gives the best Turkish score (0.795 vs 0.790), a small gain, but costs
   about 2 points on English, with higher variance between seeds.
4. **Swear words.** Offensive tweets *with* a swear word are easy for every model (94–98% caught).
   The difference is in offensive tweets *without* one (seed 1):

   | Model | EN: offensive, no swear word caught | TR: offensive, no swear word caught | TR: normal tweets wrongly flagged |
   |---|---|---|---|
   | TF-IDF baseline | 44% (SVM) | 52% (LR) | 9% |
   | DistilBERT | 59% | – | – |
   | XLM-R (same language) | 63% | 66% | 11% |
   | XLM-R (EN+TR) | – | 69% | 12% |

   The baseline mostly learns "swear word = offensive"; transformers understand more of the context,
   at the price of slightly more false alarms. Zero-shot XLM-R (English only) catches just 49% of
   Turkish tweets *with* swear words: it never learned Turkish slang.
5. Text cleaning helps every baseline by +0.4 to +1.1 points over raw text.

### Statistical significance (paired bootstrap, 10,000 resamples, seeds averaged)

| Comparison | Δ macro F1 | 95% CI | p | Significant? |
|---|---|---|---|---|
| EN: XLM-R (EN) vs best TF-IDF | +0.058 | [+0.023, +0.094] | < 0.001 | yes |
| EN: DistilBERT vs XLM-R (EN) | +0.006 | [−0.014, +0.026] | 0.54 | no |
| EN: XLM-R (EN) vs XLM-R (EN+TR) | +0.018 | [+0.001, +0.034] | 0.04 | yes (borderline) |
| TR: XLM-R (TR) vs best TF-IDF | +0.023 | [+0.007, +0.039] | 0.006 | yes |
| TR: XLM-R (EN+TR) vs XLM-R (TR) | +0.005 | [−0.003, +0.012] | 0.21 | **no** |
| TR: XLM-R (TR) vs zero-shot XLM-R (EN) | +0.132 | [+0.114, +0.150] | < 0.001 | yes |

So: transformers really beat the baselines in both languages; DistilBERT and XLM-R are tied on
English; **adding English data does not significantly help Turkish**, and adding Turkish data slightly
hurts English. `src/significance.py`, `results/significance.md`.

### Manual error analysis (60 errors of XLM-R, draft to be checked by the team)

| Category | EN FP | EN FN | TR FP | TR FN |
|---|---|---|---|---|
| Strong opinion on a sensitive topic (politics, religion, sport, violence) | 7 | 0 | 10 | 0 |
| Implicit insult without swear words | 0 | 9 | 0 | 7 |
| Sarcasm, irony or humour | 1 | 3 | 2 | 1 |
| Casual or playful swearing | 2 | 0 | 2 | 0 |
| Turkish idiom, proverb or disguised slang | 0 | 0 | 0 | 4 |
| Needs conversation context | 1 | 0 | 1 | 0 |
| Debatable gold label | 4 | 3 | 0 | 3 |

False alarms come mostly from **controversial topics** (the model confuses "sensitive" with
"offensive"); missed offences are mostly **insults without swear words**; Turkish adds **idioms and
proverbs** (e.g. "ahı tutar", "kahpe" in a proverb). About 1 in 6 sampled errors has a **debatable
gold label**, which limits how high any model can score. Tweets, categories and notes:
`results/error_analysis/manual_review.csv` (edit `src/manual_review.py` to change a category).

Full tables: `results/summary.md`. Chart: `results/figures/model_comparison.png`.
Error files for manual labelling (fill in the `category` column): `results/error_analysis/`.

## How to run

```bash
pip install -r requirements.txt
python -m src.data            # build data/processed/ and print stats
python -m src.baselines       # all TF-IDF models (~3 min on a laptop)
python -m src.summarize       # results/summary.md + results/figures/model_comparison.png
python -m src.error_analysis  # results/error_analysis/*.csv  (fill in the "category" column by hand)
streamlit run app/app.py      # demo
```

### Transformers on Google Colab
Open `notebooks/transformers_colab.ipynb` in Colab (File → Open notebook → GitHub), choose a **T4 GPU**,
add a `GITHUB_TOKEN` secret (instructions in the notebook) and **Run all**. About 1.5–2 hours.
Results are saved to Google Drive and finished runs are skipped if the session restarts.

To use the fine-tuned XLM-RoBERTa in the demo, copy `MyDrive/abusive-sentiment-detection/models/xlmr-en-tr`
into `models/xlmr-en-tr` here.

## Project structure

```
data/raw/            original datasets (en, tr)
data/processed/      train / val / test CSVs
src/data.py          loading, splits, cleaning
src/features.py      TF-IDF features + cleaning step
src/baselines.py     classical models
src/train_transformer.py   transformer fine-tuning (PyTorch)
src/summarize.py     result tables and chart
src/error_analysis.py      error files for manual analysis
notebooks/           Colab notebook
app/app.py           Streamlit demo
models/              saved baseline models (transformers stay on Drive)
results/             metrics, predictions, figures
```

## Work split
Karam: data preparation, Turkish experiments. Mohamad: English experiments, baselines.
Demo and final report: both.

## References
- Davidson et al. (2017). Automated Hate Speech Detection and the Problem of Offensive Language. ICWSM.
- Zampieri et al. (2019). Predicting the Type and Target of Offensive Posts in Social Media. NAACL.
- Çöltekin (2020). A Corpus of Turkish Offensive Language on Social Media. LREC.
- Wang et al. (2020). Galileo at SemEval-2020 Task 12. SemEval.
- Ranasinghe & Zampieri (2020). Multilingual Offensive Language Identification with Cross-lingual Embeddings. EMNLP.
