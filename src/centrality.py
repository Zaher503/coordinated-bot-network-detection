"""
centrality.py
=============
Compute and compare centrality metrics for bot vs. human nodes in the
Twitter bot-detection graph.

Metrics computed (per node)
---------------------------
* Degree centrality (in + out)
* In-degree  (raw count)
* Out-degree (raw count)
* Betweenness centrality
* Clustering coefficient (on undirected projection)

Results are returned in a DataFrame indexed by node ID, ready for
downstream analysis and visualisation.
"""

from __future__ import annotations

import logging
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# Core computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_centrality(
    G: nx.DiGraph,
    betweenness_k: Optional[int] = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compute centrality metrics for all nodes in G.

    Parameters
    ----------
    G : Directed graph (output of graph_builder.build_graph)
    betweenness_k : Use k-sample approximation for betweenness (None = exact).
                    Exact betweenness is O(VE) and can be very slow on large graphs.
    seed : Random seed for betweenness approximation.

    Returns
    -------
    DataFrame with columns:
        node, label, degree_centrality, in_degree, out_degree,
        betweenness_centrality, clustering_coeff
    """
    logger.info("Computing degree centrality …")
    deg_cent = nx.degree_centrality(G)
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    logger.info(
        f"Computing betweenness centrality "
        f"(k={betweenness_k if betweenness_k else 'exact'}) …"
    )
    if betweenness_k and G.number_of_nodes() > betweenness_k:
        betw = nx.betweenness_centrality(G, k=betweenness_k, seed=seed,
                                          normalized=True)
    else:
        betw = nx.betweenness_centrality(G, normalized=True)

    logger.info("Computing clustering coefficients (undirected projection) …")
    G_und = G.to_undirected()
    clust = nx.clustering(G_und)

    rows = []
    for node in G.nodes():
        rows.append({
            "node": node,
            "label": G.nodes[node].get("label", -1),
            "dataset": G.nodes[node].get("dataset", "unknown"),
            "degree_centrality": deg_cent.get(node, 0.0),
            "in_degree": in_deg.get(node, 0),
            "out_degree": out_deg.get(node, 0),
            "betweenness_centrality": betw.get(node, 0.0),
            "clustering_coeff": clust.get(node, 0.0),
        })

    df = pd.DataFrame(rows).set_index("node")
    logger.info(f"Centrality computed for {len(df)} nodes.")
    return df


def summary_stats(cent_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return descriptive statistics grouped by label (0=human, 1=bot).
    """
    metrics = [
        "degree_centrality", "in_degree", "out_degree",
        "betweenness_centrality", "clustering_coeff",
    ]
    metrics = [m for m in metrics if m in cent_df.columns]
    stats = cent_df.groupby("label")[metrics].describe().round(4)
    return stats


def top_nodes(cent_df: pd.DataFrame, metric: str = "betweenness_centrality",
              n: int = 20) -> pd.DataFrame:
    """Return top-n nodes sorted by the given metric."""
    return cent_df.nlargest(n, metric)[["label", metric, "in_degree", "out_degree"]]


if __name__ == "__main__":
    from src.data_loader import load_all, load_cresci_follow_edges
    from src.graph_builder import build_graph

    users = load_all()
    edges = load_cresci_follow_edges()
    G = build_graph(users, edges, max_nodes=2000)
    df = compute_centrality(G, betweenness_k=200)
    print(summary_stats(df))
    print(top_nodes(df))
