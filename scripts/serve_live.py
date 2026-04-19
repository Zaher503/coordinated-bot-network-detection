"""
serve_live.py
=============
Live-reloading dev server for the interactive HTML.

Watches:
  - src/interactive_graph.py  (re-render only)
  - data/cache/<dataset>.pkl  (re-render only)

On change, runs ``regen_html.py`` for the chosen dataset, then livereload
pushes a refresh to any connected browser tabs.

Usage:
    python scripts/serve_live.py --dataset cresci --port 8000 \
        --min-degree 2 --max-nodes 600
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from livereload import Server

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "data" / "figures"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live-reloading server for the interactive HTML.")
    p.add_argument("--dataset", default="cresci")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--min-degree", type=int, default=2)
    p.add_argument("--max-nodes", type=int, default=600)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cache_path = ROOT / "data" / "cache" / f"{args.dataset}.pkl"
    html_path = FIG_DIR / args.dataset / "interactive.html"

    if not cache_path.exists():
        print()
        print(f"  No analysis cache found for dataset '{args.dataset}'.")
        print(f"  Expected: {cache_path}")
        print()
        print(f"  Generate it first by running:")
        print(f"      python run_analysis.py --dataset {args.dataset}")
        print()
        sys.exit(1)

    def regen() -> None:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "regen_html.py"),
             "--dataset", args.dataset,
             "--min-degree", str(args.min_degree),
             "--max-nodes", str(args.max_nodes)],
            check=False,
        )

    regen()

    server = Server()
    server.watch(str(ROOT / "src" / "interactive_graph.py"), regen)
    server.watch(str(cache_path), regen)
    server.watch(str(html_path))

    url = f"http://localhost:{args.port}/{args.dataset}/interactive.html"
    print(f"\nServing {FIG_DIR}\n  → {url}\nPress Ctrl+C to stop.\n")
    server.serve(root=str(FIG_DIR), port=args.port, host="localhost", open_url_delay=None)


if __name__ == "__main__":
    main()
