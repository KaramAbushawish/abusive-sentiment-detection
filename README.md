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
| 4 | Transformers: DistilBERT (EN), XLM-RoBERTa (EN, TR), 3 seeds | ⏳ run on Colab | `notebooks/transformers_colab.ipynb` |
| 5 | Cross-lingual: EN→TR, TR→EN, EN+TR joint | ⏳ run on Colab | same notebook |
| 6 | Results tables + chart | ✅ script ready | `src/summarize.py` |
| 7 | Error analysis (false positives / negatives, manual categories) | 🟡 baseline done, transformers after Colab | `src/error_analysis.py` |
| 8 | Demo app | ✅ done (baseline), XLM-R after Colab | `app/app.py` |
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

## Results so far (test macro F1)

| Model | English | Turkish |
|---|---|---|
| TF-IDF + Logistic Regression | 0.725 | **0.768** |
| TF-IDF + Linear SVM | 0.718 | 0.766 |
| TF-IDF + Naive Bayes (Complement) | **0.730** | 0.759 |

Full cleaning helps every model by +0.4 to +1.1 points over raw text. Full tables: `results/summary.md`.
For reference, Çöltekin (2020) reports 0.773 on Turkish with a classical model.

First error-analysis finding: offensive tweets the baseline **misses** rarely contain swear words
(4% EN / 3% TR, against 53% / 37% of the offensive tweets it gets right). The baseline mostly
learns "swear word = offensive", which is what we expect the transformers to improve.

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
