# Data statement

## Source

- Provided by NextHikes IT Solutions for Project 7, through the link in the problem statement: https://docs.google.com/spreadsheets/d/1kvPdqeibXKKFQAoHp2U12u_IaLXUq-5upF6hYbTmRu0/edit?gid=1845270739#gid=1845270739
- Its size and columns match the training set of the public Kaggle competition *Natural Language Processing with Disaster Tweets* (https://www.kaggle.com/competitions/nlp-getting-started); this is the likely origin, but the provider did not state it, so it is not confirmed here.
- The brief describes 10,000 hand-classified tweets; the file provided has the number of rows below.

## Contents

- **File:** `data/raw/twitter_disaster.xlsx` (614,893 bytes), SHA-256 `e194926d32a006da46eb835f3e4b1e6ad56f354e3c98d88c5a49ec92a25ae519`.
- **Rows:** 7,613. **Columns:** `id`, `keyword`, `location`, `text`, `target`.
- **Classes:** 3,271 disaster (43.0%) and 4,342 not a disaster.
- **Missing values:** `keyword` 61, `location` 2,534.

## Licence and use

- The provider did not state a licence. The data is used here only for education and assessment within Project 7.
- If it is the Kaggle competition data, its use is governed by the competition rules; anyone reusing it should obtain it from the source.

## Known biases and limits

- English only; the tweets reflect the period, events and accounts sampled by the original collectors.
- Tweets were collected around disaster keywords, so keyword presence is not independent of the label (the keyword shortcut).
- Labels were assigned by people and are inconsistent for some near-identical tweets (resolved and documented in notebook 1).

## Privacy

- Tweets are public posts but may contain user handles, names, places and links.
- Examples published in the app and the documents are invented or generic; the service logs only text lengths and predictions; the app stores no tweet text.
- The raw file stays in the repository so the work can be reproduced and checked; remove it before any wider publication.

## Intended use

- Training and evaluating a classifier that triages English tweets as reporting a real disaster or not, with a person reviewing uncertain cases.
