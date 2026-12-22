"""
Zindi - Financial Stress Prediction (December Edition) - version 2

Same model as v1, plus features that describe *change over time* rather than
level: for every monthly metric family (deposits, withdrawals, paybill, ...)
we add month-over-month differences and the ratio of the most recent month to
the six-month average. The hypothesis is that hardship shows up as a trend,
not as a level.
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


def add_trend_features(df):
    """For each m{N}_<metric> family, add m1-m2, m1-m3, m1 minus 6-month mean,
    and the ratio m1 / (mean + eps)."""
    out = df.copy()
    families = {}
    for c in df.columns:
        if c.startswith("m") and "_" in c:
            head, metric = c.split("_", 1)
            if head[1:].isdigit():
                families.setdefault(metric, {})[int(head[1:])] = c
    new = {}
    for metric, months in families.items():
        if 1 not in months:
            continue
        m1 = df[months[1]].astype(float)
        cols = [months[k] for k in sorted(months)]
        mean6 = df[cols].astype(float).mean(axis=1)
        new[f"{metric}__m1_minus_mean6"] = m1 - mean6
        new[f"{metric}__m1_ratio_mean6"] = m1 / (mean6.abs() + 1.0)
        if 2 in months:
            new[f"{metric}__m1_minus_m2"] = m1 - df[months[2]].astype(float)
        if 3 in months:
            new[f"{metric}__m1_minus_m3"] = m1 - df[months[3]].astype(float)
        mat = df[cols].astype(float).to_numpy()
        x = np.arange(mat.shape[1], dtype=float)
        x = x - x.mean()
        denom = (x ** 2).sum()
        new[f"{metric}__trend_slope"] = (mat - mat.mean(axis=1, keepdims=True)) @ x / denom
    return pd.concat([out, pd.DataFrame(new, index=df.index)], axis=1)


train_f = add_trend_features(train)
test_f = add_trend_features(test)
print("engineered columns:", train_f.shape[1] - train.shape[1])

features = [c for c in train_f.columns if c not in ("ID", TARGET)]
cat_cols = [c for c in features if train_f[c].dtype == object]
for c in cat_cols:
    levels = sorted(set(train_f[c].dropna().unique()) | set(test_f[c].dropna().unique()))
    train_f[c] = pd.Categorical(train_f[c], categories=levels)
    test_f[c] = pd.Categorical(test_f[c], categories=levels)

X, X_test = train_f[features], test_f[features]
params = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
              l2_regularization=1.0, early_stopping=False, random_state=SEED)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(X))
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", **params)
    m.fit(X.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    print("fold", fold, "AUC:", round(roc_auc_score(y[va_idx], oof[va_idx]), 5))

print("cross-validated AUC:", round(roc_auc_score(y, oof), 5), "(v1 was 0.88371)")

final = HistGradientBoostingClassifier(categorical_features="from_dtype", **params)
final.fit(X, y)
pred = final.predict_proba(X_test)[:, 1]
out = pd.DataFrame({"ID": test["ID"], "Target": pred})
out = sub[["ID"]].merge(out, on="ID", how="left")
assert out["Target"].notna().all()
out.to_csv("submission_v2.csv", index=False)
print("wrote submission_v2.csv", out.shape)
