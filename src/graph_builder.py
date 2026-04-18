"""
graph_builder.py
================
Builds a directed NetworkX DiGraph from the loaded bot-detection datasets.

Nodes  : Twitter accounts (user_id)
Edges  : follow / mention / retweet relationships
Attributes on nodes: label (0/1), dataset, and all numeric feature columns.

Usage
-----
    from src.data_loader import load_all, load_cresci_follow_edges, load_caverlee_follow_edges
    from src.graph_builder import build_graph

    users_df = load_all()
    cresci_edges = load_cresci_follow_edges()
    caverlee_edges = load_caverlee_follow_edges()
    G = build_graph(users_df, cresci_edges, caverlee_edges)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import networkx as nx

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

# Feature columns we want to attach as node attributes
_NUMERIC_FEATURES = [
    "statuses_count", "followers_count", "friends_count",
    "favourites_count", "listed_count", "account_age_days",
    "default_profile", "default_profile_image", "geo_enabled",
    "verified", "protected",
]


def _add_nodes(G: nx.DiGraph, users_df: pd.DataFrame) -> None:
    """Add all accounts as nodes with attributes."""
    feat_cols = [c for c in _NUMERIC_FEATURES if c in users_df.columns]
    for row in users_df.itertuples(index=False):
        uid = str(row.user_id)
        attrs = {
            "label": int(row.label),
            "dataset": str(row.dataset) if hasattr(row, "dataset") else "unknown",
        }
        for col in feat_cols:
            val = getattr(row, col, np.nan)
            attrs[col] = float(val) if not pd.isna(val) else np.nan
        G.add_node(uid, **attrs)


def _add_edges_from_df(G: nx.DiGraph, edges_df: pd.DataFrame) -> int:
    """Add edges from a DataFrame with columns [source, target, edge_type]."""
    if edges_df.empty:
        return 0
    added = 0
    for row in edges_df.itertuples(index=False):
        src, tgt = str(row.source), str(row.target)
        if G.has_node(src) and G.has_node(tgt):
            G.add_edge(src, tgt, edge_type=row.edge_type)
            added += 1
    return added


def _synthetic_follow_edges(users_df: pd.DataFrame,
                             max_edges_per_bot: int = 5,
                             seed: int = 42) -> pd.DataFrame:
    """
    When no explicit edge files are available, generate a synthetic follow
    graph that mimics the known structural signature of coordinated bots:
      - Bots preferentially follow each other (dense bot cluster)
      - Bots also follow high-follower human accounts (broadcasting pattern)
      - Humans follow each other with lower density

    This is clearly labelled 'synthetic' and is only used when real edge
    data is absent.
    """
    rng = np.random.default_rng(seed)
    bot_ids = users_df.loc[users_df["label"] == 1, "user_id"].tolist()
    human_ids = users_df.loc[users_df["label"] == 0, "user_id"].tolist()

    if not bot_ids or not human_ids:
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    logger.info("  Generating synthetic follow-graph (no real edge files found) …")
    edges: list[tuple[str, str]] = []

    # Bot-to-bot: dense cluster (ring + random cross-links)
    rng.shuffle(bot_ids)
    n_b = len(bot_ids)
    for i, src in enumerate(bot_ids):
        # Ring edge
        edges.append((src, bot_ids[(i + 1) % n_b]))
        # Random cross-links (up to max_edges_per_bot)
        n_extra = min(max_edges_per_bot, n_b - 1)
        targets = rng.choice([b for b in bot_ids if b != src],
                             size=n_extra, replace=False)
        for tgt in targets:
            edges.append((src, tgt))

    # Bots follow some popular humans (high followers)
    if "followers_count" in users_df.columns:
        top_humans = (
            users_df.loc[users_df["label"] == 0]
            .nlargest(min(50, len(human_ids)), "followers_count")["user_id"]
            .tolist()
        )
    else:
        top_humans = human_ids[:min(50, len(human_ids))]

    for src in bot_ids:
        n_targets = min(3, len(top_humans))
        for tgt in rng.choice(top_humans, size=n_targets, replace=False):
            edges.append((src, tgt))

    # Human-to-human: sparse random graph
    n_h = len(human_ids)
    for i, src in enumerate(human_ids):
        n_tgts = rng.integers(1, 4)
        candidates = [h for h in human_ids if h != src]
        if not candidates:
            continue
        targets = rng.choice(candidates, size=min(n_tgts, len(candidates)),
                             replace=False)
        for tgt in targets:
            edges.append((src, tgt))

    df = pd.DataFrame(edges, columns=["source", "target"])
    df["edge_type"] = "follows"
    df = df.drop_duplicates()
    logger.info(f"  Synthetic graph: {len(df)} edges generated.")
    return df


def build_graph(
    users_df: pd.DataFrame,
    *edge_dfs: pd.DataFrame,
    synthetic_fallback: bool = True,
    max_nodes: Optional[int] = None,
    seed: int = 42,
) -> nx.DiGraph:
    """
    Build and return a directed graph.

    Parameters
    ----------
    users_df : DataFrame returned by data_loader.load_all()
    *edge_dfs : Any number of edge DataFrames (from load_cresci_follow_edges, etc.)
    synthetic_fallback : If True and no real edges exist, generate a synthetic graph.
    max_nodes : If set, subsample to this many nodes (stratified by label).
    seed : Random seed for subsampling.

    Returns
    -------
    nx.DiGraph
    """
    if users_df.empty:
        raise ValueError("users_df is empty — load datasets first.")

    # Optional stratified subsample (for large datasets)
    if max_nodes and len(users_df) > max_nodes:
        logger.info(f"Subsampling to {max_nodes} nodes (stratified by label) …")
        bots = users_df[users_df["label"] == 1]
        humans = users_df[users_df["label"] == 0]
        n_bot = min(len(bots), max_nodes // 2)
        n_human = min(len(humans), max_nodes - n_bot)
        users_df = pd.concat([
            bots.sample(n_bot, random_state=seed),
            humans.sample(n_human, random_state=seed),
        ], ignore_index=True)
        logger.info(f"  → {len(users_df)} nodes ({n_bot} bots, {n_human} humans)")

    G = nx.DiGraph()
    G.name = "TwitterBotNetwork"

    logger.info(f"Adding {len(users_df)} nodes …")
    _add_nodes(G, users_df)

    # Merge all provided edge DataFrames
    all_real_edges = [df for df in edge_dfs if not df.empty]
    total_real = 0
    for edf in all_real_edges:
        added = _add_edges_from_df(G, edf)
        total_real += added
        logger.info(f"  Added {added} real edges from edge DataFrame.")

    if total_real == 0 and synthetic_fallback:
        syn_edges = _synthetic_follow_edges(users_df, seed=seed)
        added = _add_edges_from_df(G, syn_edges)
        nx.set_graph_attr = lambda g, k, v: g.graph.update({k: v})
        G.graph["synthetic_edges"] = True
        logger.info(f"  Added {added} synthetic edges.")
    else:
        G.graph["synthetic_edges"] = False

    logger.info(
        f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
    )
    return G


def largest_weakly_connected(G: nx.DiGraph) -> nx.DiGraph:
    """Return the subgraph of the largest weakly-connected component."""
    lcc = max(nx.weakly_connected_components(G), key=len)
    sub = G.subgraph(lcc).copy()
    logger.info(f"Largest WCC: {sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges")
    return sub


def get_node_label_map(G: nx.DiGraph) -> dict[str, int]:
    """Return {node_id: label} dict (0=human, 1=bot)."""
    return {n: G.nodes[n].get("label", -1) for n in G.nodes()}


def save_graph(G: nx.DiGraph, path: Path) -> None:
    """Persist graph as GraphML (human-readable, supports attributes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # GraphML can't store NaN floats — replace with -1
    for n, data in G.nodes(data=True):
        for k, v in data.items():
            if isinstance(v, float) and np.isnan(v):
                data[k] = -1.0
    nx.write_graphml(G, str(path))
    logger.info(f"Graph saved to {path}")


def load_graph(path: Path) -> nx.DiGraph:
    """Load a previously-saved GraphML graph."""
    return nx.read_graphml(str(path))


if __name__ == "__main__":
    from src.data_loader import load_all, load_cresci_follow_edges, load_caverlee_follow_edges

    users = load_all()
    e1 = load_cresci_follow_edges()
    e2 = load_caverlee_follow_edges()
    G = build_graph(users, e1, e2, max_nodes=5000)
    print(nx.info(G))
