"""
bot_detector.py
===============
Machine-learning classifier for coordinated Twitter bot detection.

Feature vector per node
-----------------------
Network features (from centrality + link analysis + community):
  degree_centrality, in_degree, out_degree, betweenness_centrality,
  clustering_coeff, pagerank, hub_score, authority_score, community_bot_fraction

Account metadata (from dataset):
  statuses_count, followers_count, friends_count, favourites_count,
  listed_count, account_age_days, default_profile, default_profile_image,
  geo_enabled, verified, protected

Derived ratios:
  followers_friends_ratio, tweets_per_day

Models
------
* Logistic Regression (baseline)
* Random Forest        (primary)

Evaluation
----------
* Precision, Recall, F1, ROC-AUC (5-fold cross-validation on cresci-2017)
* Generalisation check on caverlee-2011 (train on cresci, test on caverlee)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# ─────────────────────────────────────────────────────────────────────────────
# Feature columns
# ─────────────────────────────────────────────────────────────────────────────

NETWORK_FEATURES = [
    "degree_centrality",
    "in_degree",
    "out_degree",
    "betweenness_centrality",
    "clustering_coeff",
    "pagerank",
    "hub_score",
    "authority_score",
]

METADATA_FEATURES = [
    "statuses_count",
    "followers_count",
    "friends_count",
    "favourites_count",
    "listed_count",
    "account_age_days",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "verified",
    "protected",
]

DERIVED_FEATURES = [
    "followers_friends_ratio",
    "tweets_per_day",
]

ALL_FEATURES = NETWORK_FEATURES + METADATA_FEATURES + DERIVED_FEATURES


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(
    cent_df: pd.DataFrame,              # from centrality.compute_centrality()
    link_df: pd.DataFrame,              # from link_analysis.compute_link_analysis()
    comm_stats: pd.DataFrame,           # from community.detect_communities()
    partition: Dict[str, int],          # node → community_id
    users_df: pd.DataFrame,             # raw user metadata
) -> pd.DataFrame:
    """
    Merge all computed features into one feature matrix indexed by node ID.

    Returns DataFrame with columns = ALL_FEATURES + ['label']
    """
    # 1. Start from centrality
    df = cent_df.copy()

    # 2. Join PageRank / HITS scores
    if not link_df.empty:
        link_cols = [c for c in ["pagerank", "hub_score", "authority_score"]
                     if c in link_df.columns]
        df = df.join(link_df[link_cols], how="left")

    # 3. Community bot-fraction
    if partition and not comm_stats.empty:
        comm_bot_frac = comm_stats.set_index("community_id")["bot_fraction"].to_dict()
        df["community_bot_fraction"] = pd.Series(
            {n: comm_bot_frac.get(partition.get(n, -1), np.nan) for n in df.index}
        )

    # 4. Account metadata from users_df
    users_indexed = users_df.set_index("user_id")
    for col in METADATA_FEATURES:
        if col in users_indexed.columns:
            df[col] = users_indexed[col].reindex(df.index).values
        else:
            df[col] = np.nan

    # 5. Derived ratios
    friends = df.get("friends_count", pd.Series(np.nan, index=df.index))
    followers = df.get("followers_count", pd.Series(np.nan, index=df.index))
    statuses = df.get("statuses_count", pd.Series(np.nan, index=df.index))
    age = df.get("account_age_days", pd.Series(np.nan, index=df.index))

    df["followers_friends_ratio"] = np.where(
        friends > 0, followers / (friends + 1e-9), 0.0
    )
    df["tweets_per_day"] = np.where(
        age > 0, statuses / (age + 1e-9), 0.0
    )

    available_features = [f for f in ALL_FEATURES if f in df.columns]
    missing = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        logger.debug(f"Missing features (will be NaN): {missing}")
        for f in missing:
            df[f] = np.nan

    return df[ALL_FEATURES + ["label"]].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Model building
# ─────────────────────────────────────────────────────────────────────────────

def _make_pipelines(seed: int = 42) -> Dict[str, Pipeline]:
    preprocessor = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    lr = Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed, C=1.0)),
    ])

    rf = Pipeline([
        ("pre", Pipeline([("impute", SimpleImputer(strategy="median"))])),
        ("clf", RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=seed,
            class_weight="balanced",
        )),
    ])

    return {"logistic_regression": lr, "random_forest": rf}


# ─────────────────────────────────────────────────────────────────────────────
# Training & evaluation
# ─────────────────────────────────────────────────────────────────────────────

def split_train_holdout(
    feature_df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split on labeled rows. Unknown labels (-1) are dropped."""
    labeled = feature_df[feature_df["label"].isin([0, 1])]
    train_df, test_df = train_test_split(
        labeled,
        test_size=test_size,
        stratify=labeled["label"],
        random_state=seed,
    )
    logger.info(
        f"Split — train: {len(train_df)} "
        f"({int(train_df['label'].sum())} bots / {int((train_df['label']==0).sum())} humans), "
        f"holdout: {len(test_df)} "
        f"({int(test_df['label'].sum())} bots / {int((test_df['label']==0).sum())} humans)"
    )
    return train_df, test_df


def cross_validate_models(
    feature_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Run stratified k-fold cross-validation for all models.

    Returns
    -------
    Dict of {model_name: DataFrame of per-fold metrics}
    """
    X = feature_df[ALL_FEATURES].values
    y = feature_df["label"].values

    # Drop rows where label is unknown
    mask = y != -1
    X, y = X[mask], y[mask]

    logger.info(f"Training set: {len(y)} samples "
                f"({y.sum()} bots / {(y==0).sum()} humans)")

    scoring = ["precision", "recall", "f1", "roc_auc"]
    results = {}

    for name, pipe in _make_pipelines(seed).items():
        logger.info(f"Cross-validating {name} ({n_folds}-fold) …")
        cv_results = cross_validate(
            pipe, X, y,
            cv=StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed),
            scoring=scoring,
            return_train_score=False,
        )
        rows = []
        for fold_i in range(n_folds):
            rows.append({
                "fold": fold_i + 1,
                "precision": cv_results["test_precision"][fold_i],
                "recall": cv_results["test_recall"][fold_i],
                "f1": cv_results["test_f1"][fold_i],
                "roc_auc": cv_results["test_roc_auc"][fold_i],
            })
        df = pd.DataFrame(rows)
        mean_row = df[["precision","recall","f1","roc_auc"]].mean().to_frame().T
        mean_row["fold"] = "mean"
        df = pd.concat([df, mean_row], ignore_index=True)
        results[name] = df

        logger.info(
            f"  {name} — "
            f"F1={df[df['fold']=='mean']['f1'].values[0]:.3f}, "
            f"AUC={df[df['fold']=='mean']['roc_auc'].values[0]:.3f}"
        )

    return results


def train_final_model(
    feature_df: pd.DataFrame,
    model_name: str = "random_forest",
    seed: int = 42,
) -> Pipeline:
    """Train a final model on the full dataset."""
    X = feature_df[ALL_FEATURES].values
    y = feature_df["label"].values
    mask = y != -1
    X, y = X[mask], y[mask]

    pipe = _make_pipelines(seed)[model_name]
    logger.info(f"Training final {model_name} on {len(y)} samples …")
    pipe.fit(X, y)
    return pipe


def evaluate_on_holdout(
    model: Pipeline,
    feature_df: pd.DataFrame,
) -> dict:
    """Evaluate a trained model on a separate holdout set."""
    X = feature_df[ALL_FEATURES].values
    y = feature_df["label"].values
    mask = y != -1
    X, y = X[mask], y[mask]

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else y_pred

    report = {
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "classification_report": classification_report(y, y_pred),
    }
    logger.info(
        f"Holdout — Precision={report['precision']:.3f}, "
        f"Recall={report['recall']:.3f}, "
        f"F1={report['f1']:.3f}, "
        f"AUC={report['roc_auc']:.3f}"
    )
    return report


def feature_importances(model: Pipeline) -> pd.DataFrame:
    """Extract feature importances from a trained Random Forest pipeline."""
    clf = model.named_steps.get("clf")
    if clf is None or not hasattr(clf, "feature_importances_"):
        logger.warning("Model does not support feature_importances_.")
        return pd.DataFrame()

    importances = clf.feature_importances_
    df = pd.DataFrame({
        "feature": ALL_FEATURES[:len(importances)],
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import json
    from src.data_loader import load_all, load_cresci_follow_edges
    from src.graph_builder import build_graph
    from src.centrality import compute_centrality
    from src.link_analysis import compute_link_analysis
    from src.community import detect_communities

    users = load_all()
    edges = load_cresci_follow_edges()
    G = build_graph(users, edges, max_nodes=3000)

    cent = compute_centrality(G, betweenness_k=300)
    link = compute_link_analysis(G)
    partition, comm_stats, mod = detect_communities(G)

    feat_df = build_feature_matrix(cent, link, comm_stats, partition, users)
    cv_results = cross_validate_models(feat_df)
    for model_name, df in cv_results.items():
        print(f"\n=== {model_name} ===")
        print(df.to_string(index=False))

    model = train_final_model(feat_df)
    fi = feature_importances(model)
    print("\nFeature Importances:")
    print(fi.to_string(index=False))
