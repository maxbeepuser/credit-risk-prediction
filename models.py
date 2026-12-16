"""Compare a constant baseline, logistic regression and boosted decision trees."""

import numpy as np
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cohort import STATUS, partition


def scores(y, probabilities):
    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier": brier_score_loss(y, probabilities),
        "log_loss": log_loss(y, probabilities),
    }


def log_odds(p):
    return logit(np.clip(p, 1e-7, 1-1e-7)).reshape(-1, 1)


def fit_and_score(x, y):
    train, calibration, test = partition(x, y)
    continuous = [key for key in x.columns if key not in STATUS]
    regression = make_pipeline(
        ColumnTransformer([("status", OneHotEncoder(handle_unknown="ignore"), STATUS),
                           ("numeric", StandardScaler(), continuous)]),
        LogisticRegression(max_iter=1000),
    )
    boosted = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                            learning_rate=.06, min_samples_leaf=80,
                                            l2_regularization=2, early_stopping=False,
                                            random_state=42)
    predictions = {"Base rate": np.full(len(test), y[train].mean())}
    for name, model in [("Logistic", regression), ("Boosted trees", boosted)]:
        model.fit(x.iloc[train], y[train])
        predictions[name] = model.predict_proba(x.iloc[test])[:, 1]

    # Fit the sigmoid on held-out calibration scores only.
    p_cal = boosted.predict_proba(x.iloc[calibration])[:, 1]
    sigmoid = LogisticRegression(C=1e4).fit(log_odds(p_cal), y[calibration])
    test_odds = log_odds(predictions["Boosted trees"])
    predictions["Calibrated trees"] = sigmoid.predict_proba(test_odds)[:, 1]
    sizes = {name: (len(idx), int(y[idx].sum())) for name, idx in
             zip(["training", "calibration", "test"], [train, calibration, test])}
    return y[test], predictions, sizes
