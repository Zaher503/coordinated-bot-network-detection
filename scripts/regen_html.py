"""
regen_html.py
=============
Regenerate the interactive HTML graph from a cached analysis run.

Loads ``data/cache/<dataset>.pkl`` (written by ``run_analysis.py``) and
re-renders ``data/figures/<dataset>/interactive.html`` with custom
``--min-degree`` / ``--max-nodes`` without re-running centrality,
community detection, or the classifier.

Usage
-----
    python scripts/regen_html.py --dataset cresci
    python scripts/regen_html.py --dataset cresci --min-degree 3 --max-nodes 400
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.visualize import plot_interactive_graph


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Regenerate interactive HTML graph from cache.")
    p.add_argument("--dataset", default="cresci",
                   help="Cache file stem under data/cache/ (e.g. 'cresci', 'all').")
    p.add_argument("--min-degree", type=int, default=2,
                   help="Drop nodes with degree below this threshold.")
    p.add_argument("--max-nodes", type=int, default=600,
                   help="Keep at most this many top-by-degree nodes.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = ROOT / "data" / "cache" / f"{args.dataset}.pkl"
    if not cache_path.exists():
        print(f"Cache not found: {cache_path}")
        print(f"Run: python run_analysis.py --dataset {args.dataset}")
        sys.exit(1)

    with open(cache_path, "rb") as f:
        state = pickle.load(f)

    path = plot_interactive_graph(
        state["G"],
        partition=state["partition"],
        cent_df=state.get("cent_df"),
        link_df=state.get("link_df"),
        max_nodes=args.max_nodes,
        min_degree=args.min_degree,
        prefix=state["dataset"],
    )
    if path:
        print(f"Regenerated → {path}")


if __name__ == "__main__":
    main()
