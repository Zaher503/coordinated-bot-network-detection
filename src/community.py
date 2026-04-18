"""
community.py
============
Louvain community detection on the Twitter bot-detection graph.

Steps
-----
1. Run Louvain on an undirected view of the graph.
2. Annotate each node with its community ID.
3. Compute per-community bot-fraction.
4. Measure overall modularity.
5. Identify 'bot clusters' (communities with >50 % bot fraction).

Requires: python-louvain  (import community as community_louvain)
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Dict, Tuple

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


def _try_louvain(G_und: nx.Graph, seed: int) -> Dict[str, int]:
    """Try python-louvain; fall back to NetworkX greedy modularity."""
    try:
        import community as community_louvain  # python-louvain
        partition = community_louvain.best_partition(G_und, random_state=seed)
        logger.info("Louvain (python-louvain) used.")
        return partition
    except ImportError:
        logger.warning("python-louvain not installed; falling back to nx greedy modularity.")
        communities = nx.community.greedy_modularity_communities(G_und)
        partition = {}
        for comm_id, comm_nodes in enumerate(communities):
            for n in comm_nodes:
                partition[n] = comm_id
        return partition


def detect_communities(
    G: nx.DiGraph,
    seed: int = 42,
) -> Tuple[Dict[str, int], pd.DataFrame, float]:
    """
    Run community detection.

    Returns
    -------
    partition : dict {node_id: community_id}
    community_stats : DataFrame with per-community summary
    modularity : float
    """
    logger.info("Running Louvain community detection …")
    G_und = G.to_undirected()

    # Remove isolated nodes for partition (they form trivial singletons)
    isolates = list(nx.isolates(G_und))
    if isolates:
        logger.info(f"  Skipping {len(isolates)} isolated nodes.")
        G_und.remove_nodes_from(isolates)

    if G_und.number_of_nodes() == 0:
        logger.warning("No non-isolated nodes; cannot detect communities.")
        return {}, pd.DataFrame(), 0.0

    partition = _try_louvain(G_und, seed)

    # Compute modularity
    try:
        import community as community_louvain
        modularity = community_louvain.modularity(partition, G_und)
    except ImportError:
        try:
            comm_sets = {}
            for node, cid in partition.items():
                comm_sets.setdefault(cid, set()).add(node)
            modularity = nx.community.modularity(G_und, list(comm_sets.values()))
        except Exception:
            modularity = float("nan")

    logger.info(f"  Communities detected: {len(set(partition.values()))}")
    logger.info(f"  Modularity: {modularity:.4f}")

    # Per-community statistics
    stats = _community_stats(G, partition)
    return partition, stats, modularity


def _community_stats(G: nx.DiGraph, partition: Dict[str, int]) -> pd.DataFrame:
    """Compute per-community size, bot count, bot fraction."""
    rows = []
    comm_to_nodes: Dict[int, list] = {}
    for node, cid in partition.items():
        comm_to_nodes.setdefault(cid, []).append(node)

    for cid, nodes in comm_to_nodes.items():
        labels = [G.nodes[n].get("label", -1) for n in nodes if n in G]
        n_bot = sum(1 for l in labels if l == 1)
        n_human = sum(1 for l in labels if l == 0)
        total = len(labels)
        bot_frac = n_bot / total if total > 0 else 0.0
        rows.append({
            "community_id": cid,
            "size": total,
            "n_bot": n_bot,
            "n_human": n_human,
            "bot_fraction": round(bot_frac, 3),
            "is_bot_cluster": bot_frac > 0.5,
        })

    df = pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
    n_bot_clusters = df["is_bot_cluster"].sum()
    logger.info(f"  Bot-majority clusters (>50% bots): {n_bot_clusters} / {len(df)}")
    return df


def annotate_graph_communities(G: nx.DiGraph,
                                partition: Dict[str, int]) -> nx.DiGraph:
    """Add 'community' attribute to each node in the graph (in-place)."""
    nx.set_node_attributes(G, partition, name="community")
    return G


if __name__ == "__main__":
    from src.data_loader import load_all, load_cresci_follow_edges
    from src.graph_builder import build_graph

    users = load_all()
    edges = load_cresci_follow_edges()
    G = build_graph(users, edges, max_nodes=2000)
    partition, stats, modularity = detect_communities(G)
    print(f"Modularity: {modularity:.4f}")
    print(stats.head(10))
