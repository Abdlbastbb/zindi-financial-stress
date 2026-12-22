# Zindi — Beginner Track: Financial Stress Prediction (December Edition)

My entry for Zindi's [Financial Stress Prediction challenge](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-12-01):
predict the probability that a mobile-money customer runs into liquidity stress in the
30 days after their observation date, from six months of transaction history.

## Result (honest)

| | |
|---|---|
| Public leaderboard score | **0.6848** |
| Public leaderboard rank | **135** of ~135 scored entries at the time of submission |
| Local 5-fold CV ROC AUC | **0.8837** |
| Submissions used | 1 of 200 |

The public split disagrees sharply with cross-validation. The entries at the top of the
public leaderboard sit at 0.9999+, which usually means the public 30% slice is being
probed with repeated submissions rather than a model that generalises. I submitted once,
with the model described below, and did not tune against the public score.

## What the model does

`train_model.py`, ~60 lines, one model:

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

## Why this shape

A single boosted-tree model on the provided aggregates is the honest floor for this
problem: single features carry almost no signal on their own (best single-feature AUC is
about 0.44, and it is inverted — deposit volume), so the signal is in interactions, which
is exactly what a gradient booster is good at. With ~1 month left on the clock, the next
things worth trying are month-over-month deltas and ratios rather than raw levels, and
calibrating the probabilities for the private split.

## How this was produced — stated plainly

I am a designer and front-end developer, not a working data scientist. This solution was
built with an AI assistant working under my direction: I chose the challenge, the framing
and the approach, reviewed the code, and I can explain what each step does and why — the
model is deliberately one readable file rather than a pipeline I could not defend. It is a
genuine entry that scores, not a claim to be a specialist.

## Reproduce

```bash
# data from the challenge Data tab: Train.csv, Test.csv, SampleSubmission.csv
python3 -m pip install pandas scikit-learn
python3 train_model.py     # writes submission.csv, prints CV AUC per fold
```
