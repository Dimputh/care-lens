"""Model zoo: 40+ classifier configurations under the project's household-grouped 5-fold CV.

Answers the professor's point that LazyPredict can fit ~40 models in a few lines: we run every usable
scikit-learn classifier plus XGBoost / LightGBM / CatBoost, class-weighted variants and ensembles, all with
the SAME folds, preprocessing and metrics as the rest of the project (LazyPredict uses one random split,
which leaks households across train/test).

Outputs: reports/results/model_zoo.csv, model_zoo.md, model_zoo.png
Usage:   python src/experiments/model_zoo.py [--jobs 6]
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import (LogisticRegression, LogisticRegressionCV, PassiveAggressiveClassifier,
                                  Perceptron, RidgeClassifier, RidgeClassifierCV, SGDClassifier)
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carelens import config as C  # noqa: E402
from carelens.data import get_dataset  # noqa: E402
from carelens.evaluate import fold_ids  # noqa: E402
from carelens.pipeline import make_preprocessor  # noqa: E402

S = C.SEED
POS_W = 10.5  # ~ negatives / positives (91.3 / 8.7), for scale_pos_weight


def zoo():
    """(name, family, estimator, needs_nonnegative_input). Single-threaded estimators: we parallelize
    across models instead."""
    lgbm = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=1, random_state=S)
    xgb = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
               eval_metric="logloss", n_jobs=1, random_state=S)
    cat = dict(iterations=500, learning_rate=0.05, depth=5, verbose=0, thread_count=1,
               allow_writing_files=False, random_seed=S)
    lr = LogisticRegression(C=0.1, max_iter=5000)
    m = [
        # linear
        ("Logistic Regression", "Linear", LogisticRegression(C=0.1, max_iter=5000), False),
        ("Logistic Regression (balanced)", "Linear", LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"), False),
        ("Logistic Regression L1", "Linear", LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=5000), False),
        ("Logistic Regression ElasticNet", "Linear", LogisticRegression(C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=5000), False),
        ("Logistic Regression CV", "Linear", LogisticRegressionCV(Cs=10, max_iter=5000, scoring="roc_auc"), False),
        ("Ridge Classifier", "Linear", RidgeClassifier(), False),
        ("Ridge Classifier CV", "Linear", RidgeClassifierCV(), False),
        ("Linear SVM", "Linear", LinearSVC(C=0.05, max_iter=10000), False),
        ("Linear SVM (balanced)", "Linear", LinearSVC(C=0.05, max_iter=10000, class_weight="balanced"), False),
        ("SGD (log loss)", "Linear", SGDClassifier(loss="log_loss", alpha=1e-3, random_state=S), False),
        ("SGD (hinge)", "Linear", SGDClassifier(loss="hinge", alpha=1e-3, random_state=S), False),
        ("SGD (modified Huber)", "Linear", SGDClassifier(loss="modified_huber", alpha=1e-3, random_state=S), False),
        ("Perceptron", "Linear", Perceptron(random_state=S), False),
        ("Passive Aggressive", "Linear", PassiveAggressiveClassifier(random_state=S), False),
        # discriminant / Bayes / distance
        ("Linear Discriminant Analysis", "Discriminant", LinearDiscriminantAnalysis(), False),
        ("Quadratic Discriminant Analysis", "Discriminant", QuadraticDiscriminantAnalysis(reg_param=0.5), False),
        ("Gaussian Naive Bayes", "Naive Bayes", GaussianNB(), False),
        ("Bernoulli Naive Bayes", "Naive Bayes", BernoulliNB(), False),
        ("Multinomial Naive Bayes", "Naive Bayes", MultinomialNB(), True),
        ("Complement Naive Bayes", "Naive Bayes", ComplementNB(), True),
        ("Nearest Centroid", "Distance", NearestCentroid(), False),
        ("k-Nearest Neighbors (k=15)", "Distance", KNeighborsClassifier(n_neighbors=15), False),
        ("k-Nearest Neighbors (k=75)", "Distance", KNeighborsClassifier(n_neighbors=75, weights="distance"), False),
        ("Label Spreading (kNN)", "Semi-supervised", LabelSpreading(kernel="knn", n_neighbors=15), False),
        # kernel SVMs
        ("SVM (RBF kernel)", "Kernel", SVC(C=1.0, kernel="rbf"), False),
        ("SVM (RBF, balanced)", "Kernel", SVC(C=1.0, kernel="rbf", class_weight="balanced"), False),
        ("Nu-SVM", "Kernel", NuSVC(nu=0.1), False),
        # neural nets
        ("Neural Net MLP (32)", "Neural net", MLPClassifier((32,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=S), False),
        ("Neural Net MLP (64-32)", "Neural net", MLPClassifier((64, 32), alpha=1e-2, early_stopping=True, max_iter=500, random_state=S), False),
        # trees and bagging
        ("Decision Tree (depth 5)", "Tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=S), False),
        ("Decision Tree (balanced)", "Tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight="balanced", random_state=S), False),
        ("Extra Tree (single)", "Tree", ExtraTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=S), False),
        ("Random Forest", "Bagging", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt", n_jobs=1, random_state=S), False),
        ("Random Forest (balanced)", "Bagging", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=1, random_state=S), False),
        ("Extra Trees", "Bagging", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=1, random_state=S), False),
        ("Extra Trees (balanced)", "Bagging", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=20, class_weight="balanced", n_jobs=1, random_state=S), False),
        ("Bagging (trees)", "Bagging", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=20), n_estimators=100, random_state=S), False),
        # boosting
        ("AdaBoost", "Boosting", AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=S), False),
        ("Gradient Boosting (sklearn)", "Boosting", GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=S), False),
        ("Hist Gradient Boosting", "Boosting", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=S), False),
        ("Hist Gradient Boosting (balanced)", "Boosting", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, class_weight="balanced", random_state=S), False),
        ("XGBoost", "Boosting", XGBClassifier(**xgb), False),
        ("XGBoost (weighted)", "Boosting", XGBClassifier(**xgb, scale_pos_weight=POS_W), False),
        ("LightGBM", "Boosting", LGBMClassifier(**lgbm), False),
        ("LightGBM (balanced)", "Boosting", LGBMClassifier(**lgbm, class_weight="balanced"), False),
        ("CatBoost", "Boosting", CatBoostClassifier(**cat), False),
        ("CatBoost (balanced)", "Boosting", CatBoostClassifier(**cat, auto_class_weights="Balanced"), False),
        # calibrated + ensembles
        ("Calibrated Linear SVM", "Calibrated", CalibratedClassifierCV(LinearSVC(C=0.05, max_iter=10000), cv=3), False),
        ("Calibrated Random Forest (isotonic)", "Calibrated", CalibratedClassifierCV(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=1, random_state=S), method="isotonic", cv=3), False),
        ("Soft Voting (LR + LightGBM + CatBoost)", "Ensemble", VotingClassifier(
            [("lr", clone(lr)), ("lgbm", LGBMClassifier(**lgbm)), ("cat", CatBoostClassifier(**cat))], voting="soft"), False),
        ("Stacking (LR, RF, LightGBM, CatBoost -> LR)", "Ensemble", StackingClassifier(
            [("lr", clone(lr)), ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=1, random_state=S)),
             ("lgbm", LGBMClassifier(**lgbm)), ("cat", CatBoostClassifier(**cat))],
            final_estimator=LogisticRegression(max_iter=5000), cv=3, stack_method="predict_proba"), False),
        # reference
        ("Dummy (prior)", "Reference", DummyClassifier(strategy="prior"), False),
    ]
    return m


def score(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1], True
        except Exception:
            pass
    return model.decision_function(X), False


def run_one(name, family, est, nonneg, X, y, folds, features):
    warnings.filterwarnings("ignore")
    steps = [("prep", make_preprocessor(features))]
    if nonneg:
        steps.append(("minmax", MinMaxScaler()))
    pipe = Pipeline(steps + [("model", est)])
    t0 = time.time()
    oof = np.zeros(len(y))
    is_prob = True
    aucs, aps = [], []
    try:
        for k in sorted(set(folds)):
            tr, te = folds != k, folds == k
            m = clone(pipe).fit(X[tr], y[tr])
            s, prob = score(m, X[te])
            is_prob &= prob
            oof[te] = s
            aucs.append(roc_auc_score(y[te], s))
            aps.append(average_precision_score(y[te], s))
        brier = brier_score_loss(y, np.clip(oof, 0, 1)) if is_prob else np.nan
        return {"model": name, "family": family, "auroc": np.mean(aucs), "auroc_sd": np.std(aucs, ddof=1),
                "auprc": np.mean(aps), "auprc_sd": np.std(aps, ddof=1), "brier": brier,
                "probabilities": is_prob, "seconds": round(time.time() - t0, 1), "status": "ok"}
    except Exception as e:  # report, don't hide
        return {"model": name, "family": family, "status": f"failed: {type(e).__name__}: {str(e)[:120]}",
                "seconds": round(time.time() - t0, 1)}


def main(jobs: int):
    ds = get_dataset()
    features = list(ds.X.columns)
    folds = fold_ids(ds.y, ds.groups)
    models = zoo()
    print(f"{len(models)} model configurations, {ds.X.shape[0]} persons, {len(features)} features", flush=True)
    t0 = time.time()
    rows = Parallel(n_jobs=jobs, verbose=5)(delayed(run_one)(n, f, e, nn, ds.X, ds.y, folds, features)
                                            for n, f, e, nn in models)
    res = pd.DataFrame(rows).sort_values("auroc", ascending=False, na_position="last").reset_index(drop=True)
    res.insert(0, "rank", range(1, len(res) + 1))
    res.to_csv(C.RESULTS / "model_zoo.csv", index=False)

    ok = res[res.status == "ok"]
    best = ok.iloc[0]
    within = ok[ok.auroc >= best.auroc - 0.01]
    lines = [
        "# Model zoo: 40+ models under household-grouped 5-fold CV", "",
        f"- Configurations run: **{len(res)}** ({len(ok)} succeeded) across **{ok.family.nunique()}** algorithm families.",
        f"- Same folds (StratifiedGroupKFold on household, seed {C.SEED}), same {len(features)} features and preprocessing for every model.",
        f"- Best: **{best.model}**, AUROC {best.auroc:.3f} ± {best.auroc_sd:.3f}, AUPRC {best.auprc:.3f}.",
        f"- **{len(within)} models are within 0.01 AUROC of the best** → model choice is not the bottleneck.",
        f"- Total runtime: {time.time() - t0:.0f} s with {jobs} parallel workers.", "",
        "| Rank | Model | Family | AUROC (mean ± sd) | AUPRC | Brier | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res.itertuples():
        if r.status == "ok":
            b = f"{r.brier:.4f}" if r.probabilities else "n/a (scores)"
            lines.append(f"| {r.rank} | {r.model} | {r.family} | {r.auroc:.3f} ± {r.auroc_sd:.3f} | {r.auprc:.3f} | {b} | {r.seconds} |")
        else:
            lines.append(f"| {r.rank} | {r.model} | {r.family} | {r.status} | | | {r.seconds} |")
    lines += ["", "Brier is shown only for models that output probabilities; score-only models (SVM, Ridge, "
              "Perceptron...) are ranked by AUROC/AUPRC on their decision scores."]
    (C.RESULTS / "model_zoo.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = ok.sort_values("auroc")
    fig, ax = plt.subplots(figsize=(8, 0.22 * len(p) + 1))
    colors = ["#E5A823" if m == best.model else ("#222222" if a >= best.auroc - 0.01 else "#9A9A9A")
              for m, a in zip(p.model, p.auroc)]
    ax.barh(p.model, p.auroc, xerr=p.auroc_sd, color=colors, error_kw={"lw": 0.6})
    ax.set_xlim(0.45, max(0.86, p.auroc.max() + 0.03)); ax.set_xlabel("AUROC (household-grouped 5-fold CV)")
    ax.axvline(best.auroc - 0.01, ls="--", lw=0.8, color="#E5A823")
    ax.set_title(f"{len(ok)} models: black = within 0.01 of the best", loc="left", fontsize=10)
    ax.tick_params(axis="y", labelsize=7); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.RESULTS / "model_zoo.png", dpi=180)
    print(res[["rank", "model", "auroc", "auprc", "seconds", "status"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    main(ap.parse_args().jobs)
