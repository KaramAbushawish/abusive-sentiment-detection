## Manual error analysis (draft)

30 English + 30 Turkish errors of XLM-RoBERTa (trained on the same language, seed 1): 15 false positives (FP) and 15 false negatives (FN) each, sampled at random.

| category                                                                          |   EN FP |   EN FN |   TR FP |   TR FN |   Total |
|:----------------------------------------------------------------------------------|--------:|--------:|--------:|--------:|--------:|
| Casual or playful swearing (no target)                                            |       2 |       0 |       2 |       0 |       4 |
| Strong opinion on a sensitive topic (politics, religion, sport, violence)         |       7 |       0 |      10 |       0 |      17 |
| Implicit insult without swear words (name-calling, mockery, demeaning comparison) |       0 |       9 |       0 |       7 |      16 |
| Sarcasm, irony or humour                                                          |       1 |       3 |       2 |       1 |       7 |
| Turkish idiom, proverb or disguised slang                                         |       0 |       0 |       0 |       4 |       4 |
| Needs conversation context                                                        |       1 |       0 |       1 |       0 |       2 |
| Debatable gold label                                                              |       4 |       3 |       0 |       3 |      10 |
