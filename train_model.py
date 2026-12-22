"""
Zindi - Beginner Track: Financial Stress Prediction (December Edition)

Goal: predict the probability that a mobile-money customer experiences
liquidity stress in the 30 days after their observation date.

Approach (kept deliberately simple and explainable):
  * every numeric column is used as-is (the six-month aggregates are already
    per-customer summaries, so no window reshaping is needed);
  * the handful of categorical columns are declared to the model as categorical
    so the gradient booster can split them directly instead of one-hot blowup;
  * one gradient-boosted tree model (scikit-learn HistGradientBoosting) with
    5-fold stratified cross-validation on ROC AUC, then refit on all rows.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "liquidity_stress_next_30d"
SEED = 42

train = pd.read_csv("Train.csv")
test = pd.read_csv("Test.csv")
sub = pd.read_csv("SampleSubmission.csv")

y = train[TARGET].astype(int).values
features = [c for c in train.columns if c not in ("ID", TARGET)]

cat_cols = [c for c in features if train[c].dtype == object]
print("rows:", len(train), "| features:", len(features), "| categorical:", cat_cols)
print("positive rate:", round(float(y.mean()), 4))

for c in cat_cols:
    levels = sorted(set(train[c].dropna().unique()) | set(test[c].dropna().unique()))
    train[c] = pd.Categorical(train[c], categories=levels)
    test[c] = pd.Categorical(test[c], categories=levels)

X = train[features]
X_test = test[features]

params = dict(
    max_iter=400,
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED,
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(X))
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", **params)
    model.fit(X.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    print("fold", fold, "AUC:", round(roc_auc_score(y[va_idx], oof[va_idx]), 5))

cv_auc = roc_auc_score(y, oof)
print("cross-validated AUC:", round(cv_auc, 5))

final = HistGradientBoostingClassifier(categorical_features="from_dtype", **params)
final.fit(X, y)
pred = final.predict_proba(X_test)[:, 1]

out = pd.DataFrame({"ID": test["ID"], "Target": pred})
out = sub[["ID"]].merge(out, on="ID", how="left")
assert out["Target"].notna().all(), "some test IDs got no prediction"
out.to_csv("submission.csv", index=False)
print("wrote submission.csv", out.shape)
print(out.head())
