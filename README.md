# Zindi — Beginner Track: Financial Stress Prediction (December Edition)

My entry for Zindi's [Financial Stress Prediction challenge](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-12-01):
predict the probability that a mobile-money customer runs into liquidity stress in the
30 days after their observation date, from six months of transaction history.

## Results (honest, both versions)

| | v1 | v2 |
|---|---|---|
| Local 5-fold CV ROC AUC | 0.8837 | **0.8877** |
| Public leaderboard score | 0.6848 | **0.6873** |
| Public leaderboard rank | 135 of ~135 scored entries | not recorded at the time of writing |
| Features | 182, as provided | 298 (182 + 116 trend features) |
| Submissions used | 1 | 2 of the 10 allowed per day |

The public split disagrees sharply with cross-validation. Entries at the top of the
public leaderboard sit at 0.9999+, which usually means the public 30% slice is being
probed with repeated submissions rather than a model that generalises. I did not tune
against the public score: v2 was one planned change (trend features), submitted once.

## What the models do

**v1 — `train_model.py`**, ~60 lines, one model:

1. **Features** — all 182 numeric/categorical columns as provided. The six-month
   aggregates (`m1_…` most recent through `m6_…` oldest) are already per-customer
   summaries, so no window reshaping is needed.
2. **Categoricals** — `gender`, `region`, `smartphone`, `segment`, `earning_pattern` are
   declared to the model as categorical (shared vocabulary between train and test), so
   the booster splits them directly instead of a one-hot blow-up.
3. **Model** — scikit-learn `HistGradientBoostingClassifier`: 400 iterations, learning
   rate 0.05, 31 leaves, min 40 samples per leaf, L2 1.0.
4. **Validation** — 5-fold stratified CV on ROC AUC (folds: 0.892, 0.885, 0.884, 0.882,
   0.876; pooled 0.8837), then refit on all 40,000 rows and predict the 30,000 test rows.
5. **Output** — raw probabilities aligned to `SampleSubmission.csv`.

**v2 — `train_model_v2.py`**, the same model with a different view of the data:

1. **Trend features** — for every monthly metric family (deposits, withdrawals, paybill,
   and so on) it adds 116 columns that describe *change* rather than level: month 1 minus
   month 2, month 1 minus month 3, month 1 minus the six-month mean, the ratio of month 1
   to that mean, and the least-squares slope across the six months.
2. **Everything else identical** — same categoricals, same hyper-parameters, same folds,
   so the CV difference (0.8837 → 0.8877) is attributable to the features and nothing else.
3. **Outcome** — CV improved by 0.004 AUC; the public score moved 0.6848 → 0.6873, which
   is a real but small gain on a split that behaves very differently from CV.

## Why this shape

A single boosted-tree model on the provided aggregates is the honest floor for this
problem: single features carry almost no signal on their own (the best single-feature AUC
is about 0.44, and it is inverted — deposit volume), so the signal is in interactions,
which is exactly what a gradient booster is good at. The trend features were the obvious
next step and they helped a little. What I would try next, in order: probability
calibration for the private split, separate models per customer segment, and only then
more feature engineering.

## How this was produced — stated plainly

I am a designer and front-end developer, not a working data scientist. Both versions were
built with an AI assistant working under my direction: I chose the challenge, the framing
and the approach, reviewed the code, and I can explain what each step does and why — the
model is deliberately one readable file rather than a pipeline I could not defend. It is a
genuine entry that scores, not a claim to be a specialist.

## Reproduce

```bash
# data from the challenge Data tab: Train.csv, Test.csv, SampleSubmission.csv
python3 -m pip install pandas scikit-learn
python3 train_model.py     # v1: writes submission.csv, prints CV AUC per fold
python3 train_model_v2.py  # v2: writes submission_v2.csv, prints CV AUC per fold
```
