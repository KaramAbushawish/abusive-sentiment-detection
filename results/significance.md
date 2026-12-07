## Paired bootstrap tests (10,000 resamples, seeds averaged, two-sided)

Δ = first system minus second system.

| comparison                                      |   Δ macro F1 | 95% CI           | p       | Significant?   |
|:------------------------------------------------|-------------:|:-----------------|:--------|:---------------|
| EN: XLM-R (EN) vs best TF-IDF (Naive Bayes)     |        0.058 | [+0.023, +0.094] | < 0.001 | yes            |
| EN: DistilBERT vs XLM-R (EN)                    |        0.006 | [-0.014, +0.026] | 0.541   | no             |
| EN: XLM-R (EN) vs XLM-R (EN+TR)                 |        0.018 | [+0.001, +0.034] | 0.039   | yes            |
| TR: XLM-R (TR) vs best TF-IDF (Log. Regression) |        0.023 | [+0.007, +0.039] | 0.006   | yes            |
| TR: XLM-R (EN+TR) vs XLM-R (TR)                 |        0.005 | [-0.003, +0.012] | 0.211   | no             |
| TR: XLM-R (TR) vs zero-shot XLM-R (EN)          |        0.132 | [+0.114, +0.150] | < 0.001 | yes            |
