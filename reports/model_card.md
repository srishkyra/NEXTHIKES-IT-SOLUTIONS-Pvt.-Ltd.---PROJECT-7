# Model card: disaster-tweet classifier

## Model details
LR-L2 + sigmoid; a logistic regression with L2 penalty on text only (word TF-IDF and character n-grams within words, 10,000 features kept by a chi-squared selection), with sigmoid calibration. Model file hash a0a9c6c396ebbd1c643e208cbf878ead9a403740bb8d6d5bd78873fb12ea63cb. Decision threshold 0.42; probabilities between 0.1067 and 0.7367 are reported as uncertain and should go to a person.

## Intended use
To flag English-language tweets that report a real disaster, so that a person can look at them first. The uncertain band exists so that the model labels automatically only when it is confident. It is not meant to decide anything about a person, and it is not a replacement for official warnings.

## Out of scope
Languages other than English (only 8 confidently non-English test tweets exist, so nothing is known about them), sources other than Twitter-style short text, and any use that treats a single label as fact.

## Training and evaluation data
5,436 training tweets and 1,360 sealed test tweets, split so that near-duplicate tweets stay on one side. Labels were assigned by hand and contain noise: the error analysis judged many of the test errors to be likely label noise.

## Performance on the sealed test set (95% interval)
F1 0.735 (0.703 to 0.768); precision 0.709 (0.661 to 0.755); recall 0.763 (0.727 to 0.800); PR-AUC 0.837; ROC-AUC 0.853; expected calibration error 0.041. In 45.9% of tweets the model is confident enough to label automatically, and those labels are right 89.6% of the time.

## Robustness
Typos, URLs, hashtags and mentions change F1 by less than the locked limit, and removing the keyword stays within its limit. Removing the keyword costs the most among the locked tests. CheckList cases show that figurative uses of a disaster word pass 87 of 100 times, but hypothetical, documentary or drill wording passes only 23 of 100 and negated wording only 8 of 100. The model reads disaster vocabulary, not meaning.

## Fairness and slices
No location group was found to be systematically worse off after adjustment; language could not be tested. Tweets located outside the USA had 21.5% errors against 23.8% in the USA. Groups are small (for example 47 tweets for Africa and India), so only large differences could have been found. The model does not use location as an input.

## Caveats and recommendations
Use the uncertain band. Expect false alarms on figurative language and misses on plain descriptions without news phrasing. Re-check the threshold if the share of real disasters in incoming tweets changes. The speed figures were measured on one machine and are repeated in the deployment tests.

## Acceptance status
9 of 22 criteria are met on the evidence of the notebook; 12 are decided in the deployment and quality-assurance section; 1 was withdrawn. Performance (AC-07): met. Scalability (AC-10): met.
