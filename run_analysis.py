"""
run_analysis.py
===============
End-to-end analysis pipeline for Twitter Bot Detection.

Usage
-----
    # Full analysis (all datasets, up to 5000 nodes)
    python run_analysis.py

    # Quick smoke-test on varol-2017 only (fast — only 2573 nodes)
    python run_analysis.py --dataset varol --max-nodes 0

    # Use only cresci-2017, subsample to 3000 nodes
    python run_analysis.py --dataset cresci --max-nodes 3000
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data_loader import (
    load_all, load_cresci2017, load_caverlee2011, load_varol2017,
    load_twibot20, load_twibot22, load_kaggle_twitter_bot,
    load_cresci_follow_edges, load_caverlee_follow_edges,
    load_twibot20_edges, load_twibot22_edges,
)
from src.graph_builder import build_graph, largest_weakly_connected
from src.centrality import compute_centrality, summary_stats, top_nodes
from src.link_analysis import compute_link_analysis
from src.community import detect_communities, annotate_graph_communities
from src.bot_detector import (
    build_feature_matrix, cross_validate_models,
    train_final_model, feature_importances, evaluate_on_holdout,
    split_train_holdout,
)
from src.visualize import generate_all_figures

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Twitter Bot Detection Analysis")
    p.add_argument(
        "--dataset",
        choices=["all", "cresci", "caverlee", "varol",
                 "twibot20", "twibot22", "kaggle"],
        default="all", help="Which dataset(s) to use."
    )
    p.add_argument(
        "--max-nodes", type=int, default=5000,
        help="Subsample graph to this many nodes (0 = no limit)."
    )
    p.add_argument(
        "--betweenness-k", type=int, default=500,
        help="k for approximated betweenness. Larger = more accurate, slower."
    )
    p.add_argument(
        "--skip-classifier", action="store_true",
        help="Skip ML classifier step (useful for quick graph exploration)."
    )
    p.add_argument(
        "--skip-viz", action="store_true",
        help="Skip figure generation."
    )
    p.add_argument(
        "--cross-validate-on-caverlee", action="store_true",
        help="After training on cresci, evaluate on caverlee-2011."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    max_nodes = args.max_nodes if args.max_nodes > 0 else None

    # ── 1. Data Loading ──────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1 — Loading datasets")
    logger.info("=" * 60)

    if args.dataset == "all":
        users_df = load_all()
        cresci_edges    = load_cresci_follow_edges()
        caverlee_edges  = load_caverlee_follow_edges()
        twibot20_edges  = load_twibot20_edges()
        twibot22_edges  = load_twibot22_edges()
    elif args.dataset == "cresci":
        users_df       = load_cresci2017()
        cresci_edges   = load_cresci_follow_edges()
        caverlee_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot20_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot22_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
    elif args.dataset == "caverlee":
        users_df       = load_caverlee2011()
        cresci_edges   = pd.DataFrame(columns=["source", "target", "edge_type"])
        caverlee_edges = load_caverlee_follow_edges()
        twibot20_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot22_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
    elif args.dataset == "twibot20":
        users_df       = load_twibot20()
        cresci_edges   = pd.DataFrame(columns=["source", "target", "edge_type"])
        caverlee_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot20_edges = load_twibot20_edges()
        twibot22_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
    elif args.dataset == "twibot22":
        users_df       = load_twibot22()
        cresci_edges   = pd.DataFrame(columns=["source", "target", "edge_type"])
        caverlee_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot20_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot22_edges = load_twibot22_edges()
    elif args.dataset == "kaggle":
        users_df       = load_kaggle_twitter_bot()
        cresci_edges   = pd.DataFrame(columns=["source", "target", "edge_type"])
        caverlee_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot20_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot22_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
    else:  # varol
        users_df       = load_varol2017()
        cresci_edges   = pd.DataFrame(columns=["source", "target", "edge_type"])
        caverlee_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot20_edges = pd.DataFrame(columns=["source", "target", "edge_type"])
        twibot22_edges = pd.DataFrame(columns=["source", "target", "edge_type"])

    if users_df.empty:
        logger.error("No user data loaded. Check that dataset files exist in data/raw/")
        sys.exit(1)

    logger.info(f"Total accounts loaded: {len(users_df)} "
                f"({users_df['label'].sum()} bots, "
                f"{(users_df['label']==0).sum()} humans)")

    # ── 2. Graph Construction ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2 — Building graph")
    logger.info("=" * 60)

    G = build_graph(users_df,
                    cresci_edges, caverlee_edges,
                    twibot20_edges, twibot22_edges,
                    synthetic_fallback=True, max_nodes=max_nodes)
    logger.info(
        f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
        f"{' [SYNTHETIC EDGES]' if G.graph.get('synthetic_edges') else ''}"
    )

    # ── 3. Centrality Analysis ───────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3 — Centrality analysis")
    logger.info("=" * 60)

    cent_df = compute_centrality(G, betweenness_k=args.betweenness_k)

    logger.info("\n--- Centrality Summary (by label) ---")
    stats = summary_stats(cent_df)
    print(stats.to_string())

    logger.info("\n--- Top 10 nodes by betweenness centrality ---")
    print(top_nodes(cent_df, "betweenness_centrality", n=10).to_string())

    # ── 4. Community Detection ───────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4 — Community detection (Louvain)")
    logger.info("=" * 60)

    partition, comm_stats, modularity = detect_communities(G)
    annotate_graph_communities(G, partition)

    logger.info(f"Modularity: {modularity:.4f}")
    logger.info(f"Number of communities: {len(comm_stats)}")
    logger.info(f"Bot-majority communities: {comm_stats['is_bot_cluster'].sum()}")
    print("\n--- Top 10 Communities by Size ---")
    print(comm_stats.head(10).to_string(index=False))

    # ── 5. Link Analysis ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5 — Link analysis (PageRank + HITS)")
    logger.info("=" * 60)

    link_df = compute_link_analysis(G)

    for metric in ["pagerank", "hub_score", "authority_score"]:
        if metric not in link_df.columns:
            continue
        by_label = link_df.groupby("label")[metric].agg(["mean", "median", "max"])
        logger.info(f"\n{metric} by label:\n{by_label.to_string()}")

    # ── 6. Bot Detector ──────────────────────────────────────────────────────
    if not args.skip_classifier:
        logger.info("=" * 60)
        logger.info("STEP 6 — Bot detection classifier")
        logger.info("=" * 60)

        feat_df = build_feature_matrix(cent_df, link_df, comm_stats,
                                       partition, users_df)

        logger.info(f"Feature matrix shape: {feat_df.shape}")

        # Only train/evaluate where ground-truth labels exist
        labeled = feat_df[feat_df["label"].isin([0, 1])]
        if len(labeled) < 10:
            logger.warning("Fewer than 10 labeled samples; skipping cross-validation.")
        else:
            # 80/20 stratified split: CV on train, final eval on untouched holdout
            train_df, holdout_df = split_train_holdout(labeled, test_size=0.20)

            cv_results = cross_validate_models(train_df, n_folds=5)
            for model_name, results_df in cv_results.items():
                logger.info(f"\n=== {model_name} cross-validation (on 80%% train) ===")
                print(results_df.to_string(index=False))

            # Train final model (Random Forest) on the 80% train split
            model = train_final_model(train_df, model_name="random_forest")
            fi_df = feature_importances(model)

            logger.info("\n--- Feature Importances ---")
            print(fi_df.to_string(index=False))

            # Evaluate on the untouched 20% holdout
            logger.info("\n=== Random Forest — 20%% holdout evaluation ===")
            holdout_report = evaluate_on_holdout(model, holdout_df)
            print(holdout_report["classification_report"])
            logger.info(f"Confusion matrix: {holdout_report['confusion_matrix']}")

            # Cross-dataset generalisation
            if args.cross_validate_on_caverlee and args.dataset != "caverlee":
                logger.info("=" * 60)
                logger.info("STEP 6b — Cross-dataset evaluation on caverlee-2011")
                logger.info("=" * 60)
                caverlee_users = load_caverlee2011()
                if not caverlee_users.empty:
                    caverlee_G = build_graph(caverlee_users,
                                            load_caverlee_follow_edges(),
                                            max_nodes=max_nodes)
                    c_cent = compute_centrality(caverlee_G, betweenness_k=args.betweenness_k)
                    c_link = compute_link_analysis(caverlee_G)
                    c_part, c_comm, _ = detect_communities(caverlee_G)
                    c_feat = build_feature_matrix(c_cent, c_link, c_comm,
                                                  c_part, caverlee_users)
                    report = evaluate_on_holdout(model, c_feat)
                    logger.info(
                        f"Caverlee-2011 holdout:"
                        f" F1={report['f1']:.3f},"
                        f" AUC={report['roc_auc']:.3f}"
                    )
                    print(report["classification_report"])
    else:
        fi_df = pd.DataFrame()

    # ── 6c. Cache intermediates ──────────────────────────────────────────────
    if "fi_df" not in dir():
        fi_df = pd.DataFrame()
    cache_dir = ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{args.dataset}.pkl"
    with open(cache_path, "wb") as f:
        pickle.dump({
            "G": G,
            "cent_df": cent_df,
            "link_df": link_df,
            "partition": partition,
            "comm_stats": comm_stats,
            "fi_df": fi_df,
            "dataset": args.dataset,
        }, f)
    logger.info(f"Cached analysis state → {cache_path}")

    # ── 7. Visualisation ─────────────────────────────────────────────────────
    if not args.skip_viz:
        logger.info("=" * 60)
        logger.info("STEP 7 — Generating figures")
        logger.info("=" * 60)

        if args.skip_classifier or "fi_df" not in dir():
            fi_df = pd.DataFrame()

        paths = generate_all_figures(G, cent_df, link_df, partition,
                                     comm_stats, fi_df, prefix=args.dataset)
        logger.info(f"Generated {len(paths)} figures:")
        for p in paths:
            logger.info(f"  {p}")

    logger.info("=" * 60)
    logger.info("Analysis complete.")
    logger.info("=" * 60)
    logger.info("")
    logger.info("To explore the interactive graph, run:")
    logger.info(f"  ./start_interactive.sh 8000 {args.dataset}")
    logger.info("then open http://localhost:8000/{0}/interactive.html".format(args.dataset))


if __name__ == "__main__":
    main()
