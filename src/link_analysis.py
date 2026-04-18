"""
link_analysis.py
================
PageRank and HITS (hubs/authorities) analysis for the Twitter bot network.

Key questions answered
----------------------
* Do bots mutually inflate each other's PageRank scores?
* Do coordinated bots act as hub nodes pointing to "authority" bot accounts?

All results are returned as DataFrames and can be merged into a centrality
DataFrame for the downstream classifier.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# PageRank
# ─────────────────────────────────────────────────────────────────────────────

def compute_pagerank(
    G: nx.DiGraph,
    alpha: float = 0.85,
    max_iter: int = 200,
    tol: float = 1.0e-6,
) -> pd.DataFrame:
    """
    Compute PageRank scores for all nodes.

    Parameters
    ----------
    G : Directed NetworkX graph.
    alpha : Damping factor (default 0.85).

    Returns
    -------
    DataFrame: node, label, pagerank
    """
    logger.info(f"Computing PageRank (α={alpha}) …")
    pr = nx.pagerank(G, alpha=alpha, max_iter=max_iter, tol=tol)
    rows = [
        {
            "node": n,
            "label": G.nodes[n].get("label", -1),
            "dataset": G.nodes[n].get("dataset", "unknown"),
            "pagerank": v,
        }
        for n, v in pr.items()
    ]
    df = pd.DataFrame(rows).set_index("node")
    logger.info(
        "PageRank stats:\n"
        f"  bots   — mean={df[df['label']==1]['pagerank'].mean():.6f}, "
        f"median={df[df['label']==1]['pagerank'].median():.6f}\n"
        f"  humans — mean={df[df['label']==0]['pagerank'].mean():.6f}, "
        f"median={df[df['label']==0]['pagerank'].median():.6f}"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# HITS  (hub/authority scores)
# ─────────────────────────────────────────────────────────────────────────────

def compute_hits(
    G: nx.DiGraph,
    max_iter: int = 200,
    tol: float = 1.0e-6,
    normalized: bool = True,
) -> pd.DataFrame:
    """
    Compute HITS hub and authority scores.

    Coordinated bots acting as amplifiers will show high hub scores (they
    point to many others).  Bot "authorities" will receive many links from
    hub bots, inflating their authority score.

    Returns
    -------
    DataFrame: node, label, hub_score, authority_score
    """
    logger.info("Computing HITS (hubs/authorities) …")
    try:
        hub_scores, auth_scores = nx.hits(
            G, max_iter=max_iter, tol=tol, normalized=normalized
        )
    except nx.PowerIterationFailedConvergence:
        logger.warning("HITS did not converge; using partial results.")
        hub_scores, auth_scores = nx.hits(G, max_iter=max_iter, tol=1e-3,
                                           normalized=normalized)

    rows = [
        {
            "node": n,
            "label": G.nodes[n].get("label", -1),
            "dataset": G.nodes[n].get("dataset", "unknown"),
            "hub_score": hub_scores.get(n, 0.0),
            "authority_score": auth_scores.get(n, 0.0),
        }
        for n in G.nodes()
    ]
    df = pd.DataFrame(rows).set_index("node")

    for grp, name in [(1, "bots"), (0, "humans")]:
        sub = df[df["label"] == grp]
        if sub.empty:
            continue
        logger.info(
            f"HITS {name} — hub mean={sub['hub_score'].mean():.6f}, "
            f"auth mean={sub['authority_score'].mean():.6f}"
        )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Combined
# ─────────────────────────────────────────────────────────────────────────────

def compute_link_analysis(G: nx.DiGraph) -> pd.DataFrame:
    """
    Compute PageRank + HITS and return a single merged DataFrame.
    """
    pr_df = compute_pagerank(G)
    hits_df = compute_hits(G)
    merged = pr_df.join(hits_df[["hub_score", "authority_score"]])
    return merged


def top_pagerank(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return df.nlargest(n, "pagerank")[["label", "pagerank"]]


def top_hubs(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return df.nlargest(n, "hub_score")[["label", "hub_score"]]


def top_authorities(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return df.nlargest(n, "authority_score")[["label", "authority_score"]]


if __name__ == "__main__":
    from src.data_loader import load_all, load_cresci_follow_edges
    from src.graph_builder import build_graph

    users = load_all()
    edges = load_cresci_follow_edges()
    G = build_graph(users, edges, max_nodes=2000)
    df = compute_link_analysis(G)
    print(df.groupby("label")[["pagerank", "hub_score", "authority_score"]].describe())
    print("\nTop 10 by PageRank:")
    print(top_pagerank(df, 10))
