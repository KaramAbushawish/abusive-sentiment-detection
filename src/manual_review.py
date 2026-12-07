"""Manual error analysis: 30 English + 30 Turkish errors of XLM-RoBERTa (same-language, seed 1).

Sample: 15 false positives + 15 false negatives per language (random_state=7).
The categories below are a FIRST DRAFT written by reading each tweet; they must be
checked by the team (especially the Turkish slang). Edit CATEGORY/NOTES here and rerun.

Run:  python -m src.manual_review
Writes results/error_analysis/manual_review.csv and manual_review_summary.md
"""
from __future__ import annotations

import pandas as pd

from src.data import ROOT

RESULTS = ROOT / "results"
SAMPLE_SEED = 7
PER_TYPE = 15

CATEGORIES = {
    1: "Casual or playful swearing (no target)",
    2: "Strong opinion on a sensitive topic (politics, religion, sport, violence)",
    3: "Implicit insult without swear words (name-calling, mockery, demeaning comparison)",
    4: "Sarcasm, irony or humour",
    5: "Turkish idiom, proverb or disguised slang",
    6: "Needs conversation context",
    7: "Debatable gold label",
}

# index in sample order (en FP 0-14, en FN 15-29, tr FP 30-44, tr FN 45-59) -> (category, note)
REVIEW = {
    0: (2, "sports opinion; 'hater' probably triggers it"),
    1: (7, "accuses a person of being a spy; arguably offensive"),
    2: (1, "'Fuck I cried' about a film, no target"),
    3: (2, "political claim with #MAGA"),
    4: (6, "'And dicks.' could be an insult or a joke, depends on the thread"),
    5: (7, "calls Serena Williams 'entitled and a bully'; arguably offensive"),
    6: (1, "'is the shit' is praise in slang"),
    7: (4, "all-caps joke hashtag"),
    8: (2, "gun-control opinion"),
    9: (2, "party-political claim"),
    10: (7, "'Hope they televise your demise' reads as a threat; label NOT is doubtful"),
    11: (2, "opinion on hate-crime laws"),
    12: (2, "reports a killing; violent topic, not an insult"),
    13: (7, "calls a person a cheater and thief; arguably offensive"),
    14: (2, "neutral news about sex-change law; sensitive vocabulary"),
    15: (3, "accuses a group of hatred of Jews, no swear words"),
    16: (3, "calls an ideology 'inherently evil'"),
    17: (4, "sarcastic 'white mask privilege' joke"),
    18: (3, "hostile hashtags against a country (#fakedemocracy, #shameonSpain)"),
    19: (7, "political criticism; OFF label is debatable"),
    20: (4, "sarcasm: 'conservatives support school shootings'"),
    21: (3, "conspiracy accusation against a group"),
    22: (3, "'DC cronies', mild name-calling"),
    23: (7, "insult only inside a joke hashtag (#...IsALoser)"),
    24: (4, "sarcastic list about Trump with 🤔"),
    25: (3, "insult hidden in a hashtag: #racebaiter"),
    26: (3, "violent metaphor: 'they want another death... we will oblige'"),
    27: (3, "mocking nickname 'Beeto'"),
    28: (7, "reads as plain political opinion; OFF label is debatable"),
    29: (3, "mockery of liberals, no swear words"),
    30: (1, "playful scolding of a child in the family ('edepsiz')"),
    31: (2, "political argument naming HDP/PKK"),
    32: (2, "religious verse quoting 'küfür', 'cehennem'"),
    33: (2, "angry sports-fan criticism, no insult word"),
    34: (2, "election strategy talk"),
    35: (2, "praise of a speech; political hashtag (#DemirtaşBizimle) triggers it"),
    36: (2, "general complaint ('saçma sapan')"),
    37: (2, "criticism mentioning 'nefret' (hate)"),
    38: (4, "friendly joke with emojis"),
    39: (1, "compliment containing a sexual word ('sexsilik')"),
    40: (2, "advice to men about women; gendered topic"),
    41: (4, "self-ironic 'we are psychopaths' joke"),
    42: (2, "football criticism in capitals"),
    43: (6, "reply in an argument; target unclear without the thread"),
    44: (2, "speculation about an assassination; violent topic"),
    45: (7, "'everyone has gone mad' about Eurovision; OFF label is debatable"),
    46: (3, "condemns 'ahlaksızlık' (immorality) and demands punishment"),
    47: (5, "idiom 'kusmama ramak kaldı' (almost made me vomit) as an insult"),
    48: (3, "condescending sports banter ('Şaka mısın kardeş?')"),
    49: (4, "ironic 'canımın içi' (my dear) with a hostile wish"),
    50: (3, "stereotype: 'made in China, what do you expect'"),
    51: (3, "'ağlaklı tiyatro' (whiny theatre), insult without swear words"),
    52: (3, "sexual solicitation, no swear words"),
    53: (5, "proverb containing the slur 'kahpe'"),
    54: (7, "angry rant about noise, no clear target"),
    55: (7, "mild distrust of a person; OFF label is debatable"),
    56: (3, "demeaning comparison: 'even mandarins are more human than you'"),
    57: (5, "disguised spelling 'face fuuk'"),
    58: (3, "mockery: 'my crying about the agenda'"),
    59: (5, "curse idioms 'ahı tutar', 'burnumdan getirdiğin'"),
}


def sample() -> pd.DataFrame:
    parts = []
    for lang in ("en", "tr"):
        d = pd.read_csv(RESULTS / "predictions" / f"xlm-roberta-base__train-{lang}__seed1__test-{lang}.csv",
                        dtype={"id": str}, keep_default_na=False)
        fp = d[(d.pred == 1) & (d.label == 0)].sample(PER_TYPE, random_state=SAMPLE_SEED).assign(error="false positive")
        fn = d[(d.pred == 0) & (d.label == 1)].sample(PER_TYPE, random_state=SAMPLE_SEED).assign(error="false negative")
        parts.append(pd.concat([fp, fn]).assign(lang=lang))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    s = sample()
    s["category_id"] = [REVIEW[i][0] for i in range(len(s))]
    s["category"] = s["category_id"].map(CATEGORIES)
    s["note"] = [REVIEW[i][1] for i in range(len(s))]
    s["reviewed_by"] = "draft (Claude) - to be checked"
    out = RESULTS / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    s[["lang", "error", "id", "text", "label", "pred", "prob_off", "category_id", "category", "note", "reviewed_by"]] \
        .to_csv(out / "manual_review.csv", index=False)

    table = (s.assign(col=s["lang"].str.upper() + " " + s["error"].str.replace("false ", "F").str[:2].str.upper())
             .pivot_table(index="category", columns="col", values="id", aggfunc="count", fill_value=0))
    table = table.reindex(columns=["EN FP", "EN FN", "TR FP", "TR FN"], fill_value=0)
    table = table.reindex([CATEGORIES[k] for k in sorted(CATEGORIES)]).fillna(0).astype(int)
    table["Total"] = table.sum(axis=1)
    md = ["## Manual error analysis (draft)", "",
          "30 English + 30 Turkish errors of XLM-RoBERTa (trained on the same language, seed 1): "
          "15 false positives (FP) and 15 false negatives (FN) each, sampled at random.", "",
          table.to_markdown(), ""]
    (out / "manual_review_summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
