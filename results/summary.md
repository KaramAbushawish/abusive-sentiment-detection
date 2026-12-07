# Results summary

Main metric: **macro F1** on the official test sets. Transformer scores are mean ± std over 3 seeds.

## 1. Model comparison (same-language test)

| Model                       | Trained on   | Test   | Macro F1      | Precision     | Recall        |
|:----------------------------|:-------------|:-------|:--------------|:--------------|:--------------|
| distilbert-base-uncased     | EN           | EN     | 0.794 ± 0.003 | 0.788 ± 0.006 | 0.802 ± 0.004 |
| xlm-roberta-base            | EN           | EN     | 0.788 ± 0.002 | 0.779 ± 0.002 | 0.799 ± 0.002 |
| xlm-roberta-base            | EN+TR        | EN     | 0.770 ± 0.013 | 0.759 ± 0.012 | 0.794 ± 0.009 |
| TF-IDF + NaiveBayes         | EN           | EN     | 0.730         | 0.778         | 0.709         |
| TF-IDF + LogisticRegression | EN           | EN     | 0.725         | 0.725         | 0.724         |
| TF-IDF + LinearSVM          | EN           | EN     | 0.718         | 0.714         | 0.722         |
| xlm-roberta-base            | EN+TR        | TR     | 0.795 ± 0.002 | 0.781 ± 0.002 | 0.814 ± 0.006 |
| xlm-roberta-base            | TR           | TR     | 0.790 ± 0.003 | 0.777 ± 0.007 | 0.808 ± 0.004 |
| TF-IDF + LogisticRegression | TR           | TR     | 0.768         | 0.769         | 0.766         |
| TF-IDF + LinearSVM          | TR           | TR     | 0.766         | 0.765         | 0.767         |
| TF-IDF + NaiveBayes         | TR           | TR     | 0.759         | 0.746         | 0.775         |

## 2. Cross-lingual transfer (XLM-RoBERTa, macro F1)

Off-diagonal cells = the model never saw a labelled tweet in the test language.

|             | test EN       | test TR       |
|:------------|:--------------|:--------------|
| train EN    | 0.788 ± 0.002 | 0.659 ± 0.005 |
| train EN+TR | 0.770 ± 0.013 | 0.795 ± 0.002 |
| train TR    | 0.707 ± 0.011 | 0.790 ± 0.003 |

_Runs found: 12 (distilbert-base-uncased en: 3 seeds, xlm-roberta-base en: 3 seeds, xlm-roberta-base en+tr: 3 seeds, xlm-roberta-base tr: 3 seeds)_

## 3. Effect of text cleaning (TF-IDF baselines, test macro F1)

raw = no preprocessing; light = unify @mentions and links; full = light + hashtags, repeated letters, language-aware lowercasing.

|                              |    raw |   light |   full |   full - raw |
|:-----------------------------|-------:|--------:|-------:|-------------:|
| ('en', 'LinearSVM')          | 0.71   |  0.7097 | 0.7178 |       0.0078 |
| ('en', 'LogisticRegression') | 0.7148 |  0.7111 | 0.7248 |       0.01   |
| ('en', 'NaiveBayes')         | 0.7256 |  0.7216 | 0.7296 |       0.004  |
| ('tr', 'LinearSVM')          | 0.755  |  0.7542 | 0.7662 |       0.0112 |
| ('tr', 'LogisticRegression') | 0.7589 |  0.7555 | 0.7676 |       0.0087 |
| ('tr', 'NaiveBayes')         | 0.748  |  0.7488 | 0.7586 |       0.0106 |
