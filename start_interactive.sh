#!/usr/bin/env bash
# Live-reloading dev server for the interactive HTML.
#
# Watches src/interactive_graph.py and data/cache/<dataset>.pkl; on change,
# re-runs regen_html.py and pushes a browser refresh.
#
# Usage:
#   ./start_interactive.sh                         # port 8000, dataset cresci
#   ./start_interactive.sh 8080                    # custom port
#   ./start_interactive.sh 8000 all                # custom port + dataset
#   ./start_interactive.sh 8000 cresci 3 400       # + min_degree + max_nodes

set -e

PORT="${1:-8000}"
DATASET="${2:-cresci}"
MIN_DEGREE="${3:-2}"
MAX_NODES="${4:-600}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
CACHE_FILE="$ROOT/data/cache/$DATASET.pkl"

if [ ! -f "$CACHE_FILE" ]; then
  echo
  echo "  No analysis cache found for dataset '$DATASET'."
  echo "  Expected: $CACHE_FILE"
  echo
  echo "  Generate it first by running:"
  echo "      python run_analysis.py --dataset $DATASET"
  echo
  echo "  Then re-run this script:"
  echo "      ./start_interactive.sh $PORT $DATASET"
  echo
  exit 1
fi

exec python "$ROOT/scripts/serve_live.py" \
  --dataset "$DATASET" \
  --port "$PORT" \
  --min-degree "$MIN_DEGREE" \
  --max-nodes "$MAX_NODES"
