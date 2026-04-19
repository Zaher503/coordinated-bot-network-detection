"""
visualize.py
============
All publication-quality plots for the Twitter bot-detection analysis.

Figures produced
----------------
1. degree_distribution.png   – Log-log degree distribution (power-law check)
2. centrality_boxplots.png   – Centrality metric distributions: bots vs. humans
3. pagerank_distribution.png – PageRank score histograms/KDE: bots vs. humans
4. community_detection.png   – Network coloured by community & bot fraction
5. subgraph_bot_vs_human.png – Side-by-side bot cluster vs. human cluster
6. feature_importance.png    – Random Forest feature importance bar chart

All figures are saved to data/figures/ (created if not present).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/notebook use
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.colors import Normalize
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

FIGURES_DIR = Path(__file__).resolve().parent.parent / "data" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Color palette
BOT_COLOR = "#e63946"      # vivid red
HUMAN_COLOR = "#457b9d"    # steel blue
PALETTE = {0: HUMAN_COLOR, 1: BOT_COLOR}
LABEL_NAME = {0: "Human", 1: "Bot"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig: plt.Figure, filename: str, prefix: Optional[str] = None) -> Path:
    out_dir = FIGURES_DIR / prefix if prefix else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path)
    plt.close(fig)
    logger.info(f"Saved figure → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 1. Degree Distribution (log-log)
# ─────────────────────────────────────────────────────────────────────────────

def plot_degree_distribution(G: nx.DiGraph, prefix: Optional[str] = None) -> Path:
    """Log-log degree distribution; checks for power-law behaviour."""
    degrees = [d for _, d in G.degree()]
    degree_count = pd.Series(degrees).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(degree_count.index, degree_count.values,
               s=18, alpha=0.7, color="#264653", edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree (log scale)")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Degree Distribution of the Twitter Bot Network\n"
                 "(log-log scale — straight line ≈ power law)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    return _save(fig, "degree_distribution.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Centrality Boxplots
# ─────────────────────────────────────────────────────────────────────────────

def plot_centrality_boxplots(cent_df: pd.DataFrame, prefix: Optional[str] = None) -> Path:
    """Side-by-side boxplots for each centrality metric, bots vs. humans."""
    metrics = [
        ("degree_centrality",    "Degree Centrality"),
        ("betweenness_centrality", "Betweenness Centrality"),
        ("clustering_coeff",     "Clustering Coefficient"),
        ("in_degree",            "In-Degree (raw)"),
        ("out_degree",           "Out-Degree (raw)"),
    ]
    available = [(col, name) for col, name in metrics if col in cent_df.columns]
    if not available:
        logger.warning("No centrality metrics available for boxplots.")
        return None

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]

    plot_df = cent_df[cent_df["label"].isin([0, 1])].copy()
    plot_df["Group"] = plot_df["label"].map(LABEL_NAME)

    for ax, (col, title) in zip(axes, available):
        sns.boxplot(
            data=plot_df, x="Group", y=col,
            palette={LABEL_NAME[0]: HUMAN_COLOR, LABEL_NAME[1]: BOT_COLOR},
            order=[LABEL_NAME[0], LABEL_NAME[1]],
            showfliers=False, linewidth=1.2, ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle("Centrality Metrics: Bots vs. Humans", fontsize=14,
                 fontweight="bold", y=1.02)
    return _save(fig, "centrality_boxplots.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 3. PageRank Distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_pagerank_distribution(link_df: pd.DataFrame, prefix: Optional[str] = None) -> Path:
    """KDE + histogram of PageRank scores for bots vs. humans."""
    if "pagerank" not in link_df.columns:
        logger.warning("No pagerank column in link_df.")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    plot_df = link_df[link_df["label"].isin([0, 1])].copy()
    for label, name, color in [(0, "Human", HUMAN_COLOR), (1, "Bot", BOT_COLOR)]:
        sub = plot_df[plot_df["label"] == label]["pagerank"]
        sns.histplot(sub, ax=axes[0], color=color, alpha=0.55, stat="density",
                     bins=40, label=name, kde=False)
        sns.kdeplot(sub, ax=axes[1], color=color, label=name, linewidth=2)

    for ax, title in zip(axes, ["PageRank Distribution (Histogram)",
                                  "PageRank Distribution (KDE)"]):
        ax.set_xlabel("PageRank Score")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend()

    fig.suptitle("PageRank: Bots vs. Humans", fontsize=14, fontweight="bold")
    return _save(fig, "pagerank_distribution.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Community Detection Visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_community_detection(
    G: nx.DiGraph,
    partition: Dict[str, int],
    comm_stats: pd.DataFrame,
    max_nodes: int = 500,
    seed: int = 42,
    prefix: Optional[str] = None,
) -> Path:
    """
    Visualise a subgraph with nodes coloured by community.
    Node border colour indicates bot (red) or human (blue) ground truth.
    """
    # Subsample for rendering
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    if len(nodes) > max_nodes:
        nodes = rng.choice(nodes, size=max_nodes, replace=False).tolist()
    sub = G.subgraph(nodes).copy()

    # Community colour map
    comm_ids = sorted(set(partition.get(n, 0) for n in sub.nodes()))
    cmap_fn = cm.get_cmap("tab20", len(comm_ids))
    comm_colors = {cid: cmap_fn(i) for i, cid in enumerate(comm_ids)}
    node_colors = [comm_colors.get(partition.get(n, 0), (0.5, 0.5, 0.5, 1.0))
                   for n in sub.nodes()]
    node_borders = [BOT_COLOR if sub.nodes[n].get("label") == 1 else HUMAN_COLOR
                    for n in sub.nodes()]

    fig, ax = plt.subplots(figsize=(10, 10))
    pos = nx.spring_layout(sub, seed=seed, k=0.3)
    nx.draw_networkx_nodes(sub, pos, node_color=node_colors,
                           edgecolors=node_borders, linewidths=0.8,
                           node_size=30, ax=ax)
    nx.draw_networkx_edges(sub, pos, alpha=0.2, arrows=False,
                           edge_color="#aaaaaa", ax=ax)
    ax.set_title(
        f"Community Detection Result (n={sub.number_of_nodes()} nodes shown)\n"
        "Node fill = community; border = red(bot) / blue(human)",
        fontsize=12
    )
    ax.axis("off")

    # Legend patches for top communities by bot fraction
    if not comm_stats.empty:
        top = comm_stats.head(5)
        patches = []
        for _, row in top.iterrows():
            cid = int(row["community_id"])
            col = comm_colors.get(cid, (0.5, 0.5, 0.5, 1.0))
            patches.append(mpatches.Patch(
                color=col,
                label=f"C{cid} (n={int(row['size'])}, "
                      f"{row['bot_fraction']*100:.0f}% bot)"
            ))
        ax.legend(handles=patches, title="Top communities", loc="upper left",
                  fontsize=8, title_fontsize=9)

    return _save(fig, "community_detection.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bot cluster vs. Human cluster subgraph
# ─────────────────────────────────────────────────────────────────────────────

def plot_bot_vs_human_subgraph(
    G: nx.DiGraph,
    partition: Dict[str, int],
    comm_stats: pd.DataFrame,
    n_each: int = 80,
    seed: int = 42,
    prefix: Optional[str] = None,
) -> Path:
    """Side-by-side: densest bot cluster vs. largest human cluster."""
    rng = np.random.default_rng(seed)

    if comm_stats.empty or not partition:
        logger.warning("No community data; skipping bot/human subgraph plot.")
        return None

    bot_clusters = comm_stats[comm_stats["is_bot_cluster"]].nlargest(1, "size")
    human_clusters = comm_stats[~comm_stats["is_bot_cluster"]].nlargest(1, "size")

    def sample_subgraph(cid: int, n: int) -> nx.DiGraph:
        members = [node for node, c in partition.items()
                   if c == cid and node in G]
        if len(members) > n:
            members = rng.choice(members, size=n, replace=False).tolist()
        return G.subgraph(members).copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    drawn = False

    for ax, cluster_df, title, default_color in [
        (axes[0], bot_clusters, "Bot-Majority Cluster", BOT_COLOR),
        (axes[1], human_clusters, "Human-Majority Cluster", HUMAN_COLOR),
    ]:
        if cluster_df.empty:
            ax.text(0.5, 0.5, "No such cluster", ha="center", va="center")
            ax.axis("off")
            continue
        cid = int(cluster_df.iloc[0]["community_id"])
        sub = sample_subgraph(cid, n_each)
        if sub.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "Empty cluster", ha="center", va="center")
            ax.axis("off")
            continue
        pos = nx.spring_layout(sub, seed=seed)
        node_colors = [
            BOT_COLOR if sub.nodes[n].get("label") == 1 else HUMAN_COLOR
            for n in sub.nodes()
        ]
        nx.draw_networkx_nodes(sub, pos, node_color=node_colors,
                               node_size=60, alpha=0.85, ax=ax)
        nx.draw_networkx_edges(sub, pos, alpha=0.3, arrows=True,
                               arrowstyle="->", arrowsize=8,
                               edge_color="#888888", ax=ax)
        ax.set_title(
            f"{title}\n(Community {cid}, "
            f"{int(cluster_df.iloc[0]['n_bot'])} bots, "
            f"{int(cluster_df.iloc[0]['n_human'])} humans)",
            fontsize=11
        )
        ax.axis("off")
        drawn = True

    bot_patch = mpatches.Patch(color=BOT_COLOR, label="Bot")
    human_patch = mpatches.Patch(color=HUMAN_COLOR, label="Human")
    fig.legend(handles=[bot_patch, human_patch], loc="lower center",
               ncol=2, fontsize=10)
    fig.suptitle("Bot Cluster vs. Human Cluster", fontsize=14, fontweight="bold")

    return _save(fig, "subgraph_bot_vs_human.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance(fi_df: pd.DataFrame, prefix: Optional[str] = None) -> Path:
    """Horizontal bar chart of Random Forest feature importances."""
    if fi_df.empty:
        logger.warning("Feature importance DataFrame is empty.")
        return None

    fig, ax = plt.subplots(figsize=(8, max(4, len(fi_df) * 0.38)))
    cmap = cm.get_cmap("RdYlGn", len(fi_df))
    colors = [cmap(i / len(fi_df)) for i in range(len(fi_df))][::-1]

    bars = ax.barh(fi_df["feature"][::-1], fi_df["importance"][::-1],
                   color=colors, edgecolor="white", height=0.65)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)")
    ax.set_title("Random Forest Feature Importances\n"
                 "for Twitter Bot Detection", fontsize=13, fontweight="bold")
    ax.set_xlim(0, fi_df["importance"].max() * 1.18)
    return _save(fig, "feature_importance.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Interactive HTML graph (pyvis)
# ─────────────────────────────────────────────────────────────────────────────

def plot_interactive_graph(
    G: nx.DiGraph,
    partition: Optional[Dict[str, int]] = None,
    max_nodes: int = 3000,
    seed: int = 42,
    prefix: Optional[str] = None,
) -> Optional[Path]:
    """Interactive HTML follow-graph (pyvis). Zoom/pan/click in browser."""
    try:
        from pyvis.network import Network
    except ImportError:
        logger.warning("pyvis not installed — skipping interactive graph. "
                       "Install with: pip install pyvis")
        return None

    nodes = list(G.nodes())
    if len(nodes) > max_nodes:
        rng = np.random.default_rng(seed)
        nodes = rng.choice(nodes, size=max_nodes, replace=False).tolist()
        sub = G.subgraph(nodes).copy()
        logger.info(f"Interactive graph subsampled {len(nodes)}/{G.number_of_nodes()} nodes.")
    else:
        sub = G

    net = Network(height="800px", width="100%", bgcolor="#ffffff",
                  font_color="#222222", directed=True, notebook=False,
                  cdn_resources="remote")
    net.force_atlas_2based(gravity=-50, spring_length=100, damping=0.6)

    degrees = dict(sub.degree())
    max_deg = max(degrees.values(), default=1) or 1

    for n in sub.nodes():
        lbl = sub.nodes[n].get("label", -1)
        color = BOT_COLOR if lbl == 1 else (HUMAN_COLOR if lbl == 0 else "#888888")
        deg = degrees.get(n, 0)
        size = 6 + (deg / max_deg) * 24
        comm = partition.get(n, "?") if partition else "?"
        kind = "Bot" if lbl == 1 else "Human" if lbl == 0 else "Unknown"
        title = (f"ID: {n}<br>Label: {kind}<br>"
                 f"Degree: {deg}<br>Community: {comm}")
        net.add_node(str(n), label="", title=title, color=color, size=size)

    for u, v in sub.edges():
        net.add_edge(str(u), str(v), color="#cccccc", width=0.3)

    out_dir = FIGURES_DIR / prefix if prefix else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "interactive.html"
    net.write_html(str(path), notebook=False, open_browser=False)
    logger.info(f"Saved interactive graph → {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 8. HITS Hub score distribution
# ─────────────────────────────────────────────────────────────────────────────

def plot_hits_distribution(link_df: pd.DataFrame, prefix: Optional[str] = None) -> Path:
    """KDE comparison of hub and authority scores."""
    if "hub_score" not in link_df.columns:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_df = link_df[link_df["label"].isin([0, 1])].copy()

    for col, ax, title in [
        ("hub_score", axes[0], "Hub Score (HITS)"),
        ("authority_score", axes[1], "Authority Score (HITS)"),
    ]:
        for label, name, color in [(0, "Human", HUMAN_COLOR), (1, "Bot", BOT_COLOR)]:
            sub = plot_df[plot_df["label"] == label][col]
            sns.kdeplot(sub, ax=ax, color=color, label=name, linewidth=2)
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend()

    fig.suptitle("HITS Scores: Bots vs. Humans", fontsize=14, fontweight="bold")
    return _save(fig, "hits_distribution.png", prefix=prefix)


# ─────────────────────────────────────────────────────────────────────────────
# Master function
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures(
    G: nx.DiGraph,
    cent_df: pd.DataFrame,
    link_df: pd.DataFrame,
    partition: Dict[str, int],
    comm_stats: pd.DataFrame,
    fi_df: pd.DataFrame,
    prefix: Optional[str] = None,
) -> List[Optional[Path]]:
    """Generate and save all analysis figures. Returns list of saved paths."""
    paths = []
    paths.append(plot_degree_distribution(G, prefix=prefix))
    paths.append(plot_centrality_boxplots(cent_df, prefix=prefix))
    paths.append(plot_pagerank_distribution(link_df, prefix=prefix))
    paths.append(plot_hits_distribution(link_df, prefix=prefix))
    paths.append(plot_community_detection(G, partition, comm_stats, prefix=prefix))
    paths.append(plot_bot_vs_human_subgraph(G, partition, comm_stats, prefix=prefix))
    paths.append(plot_feature_importance(fi_df, prefix=prefix))
    paths.append(plot_interactive_graph(G, partition, prefix=prefix))
    return [p for p in paths if p is not None]


if __name__ == "__main__":
    from src.data_loader import load_all, load_cresci_follow_edges
    from src.graph_builder import build_graph
    from src.centrality import compute_centrality
    from src.link_analysis import compute_link_analysis
    from src.community import detect_communities, annotate_graph_communities
    from src.bot_detector import (build_feature_matrix, train_final_model,
                                   feature_importances)

    users = load_all()
    edges = load_cresci_follow_edges()
    G = build_graph(users, edges, max_nodes=3000)

    cent = compute_centrality(G, betweenness_k=300)
    link = compute_link_analysis(G)
    partition, comm_stats, mod = detect_communities(G)
    annotate_graph_communities(G, partition)

    feat_df = build_feature_matrix(cent, link, comm_stats, partition, users)
    model = train_final_model(feat_df)
    fi = feature_importances(model)

    paths = generate_all_figures(G, cent, link, partition, comm_stats, fi)
    print(f"\nGenerated {len(paths)} figures:")
    for p in paths:
        print(f"  {p}")
