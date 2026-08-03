# Detection of Coordinated Twitter Bot Networks

**CECS 427 — Final Project**  
California State University, Long Beach

> **About this copy.** This was a **group** project. It is mirrored here from the
> original team repository with the full commit history preserved, so every
> contributor's work stays attributed to them. Original contributors: **Kien**,
> **Luwuinnz**, **StormHooper**, and **Zaher Abbara**. Run `git log` for the
> per-commit breakdown.
>
> The course rubric and the graded report have been removed from this copy.

---

## Overview

This project investigates how automated bot accounts organize and interact within Twitter networks to amplify content and manipulate online discourse. Using publicly available and request-access labeled datasets, we model Twitter as a directed graph where nodes represent accounts and edges represent follow relationships.

We apply a multi-layered analysis pipeline:
- **Network structure** — degree, betweenness centrality, and clustering coefficients to characterize bot vs. human behavior
- **Community detection** — Louvain algorithm to surface coordinated bot clusters
- **Link analysis** — PageRank and HITS (hubs/authorities) to measure influence amplification
- **Machine learning** — Random Forest + Logistic Regression classifier trained on account metadata + derived ratios

The result is a reproducible, end-to-end Python pipeline that identifies coordinated bot clusters with high precision and proposes data-grounded strategies for reducing bot-driven manipulation on social media platforms.

---

## Course Concepts Applied

| Concept | Where Applied |
|---------|--------------|
| **Graph theory & directed networks** | Follow-graph construction (DiGraph) |
| **Degree centrality** | In/out-degree per account — bots show high out-degree (mass following) |
| **Betweenness centrality** | Identifies broker bots bridging clusters |
| **Clustering coefficient** | Bots cluster poorly; humans form tight groups |
| **Community detection** | Louvain algorithm — bot-majority clusters identified |
| **Cascades & diffusion** | Bots act as amplifiers; mass-following propagates content |
| **Epidemic analogy (SIR)** | Bots as super-spreaders of misinformation |
| **PageRank** | Bots mutually inflate each other's authority scores |
| **Hubs & Authorities (HITS)** | Coordinated bots act as hubs pointing to authority accounts |
| **Small-world / power-law** | Degree distribution log-log plot |

---

## Datasets

This project uses **six labeled datasets** across three access tiers.

### Tier 1 — Public Direct Download (IU Bot Repository)

| Dataset | Description | Size |
|---------|-------------|------|
| `cresci-2017` | Genuine accounts + 7 classes of social & traditional spambots | ~444 MB |
| `caverlee-2011` | 22k content polluters + 19k legitimate users with tweet data | ~251 MB |
| `varol-2017` | 2,573 annotated account IDs with bot/human labels | 15 KB |

```powershell
# PowerShell — run from project root
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2017/cresci-2017.csv.zip" -OutFile "data\raw\cresci-2017.csv.zip" -UseBasicParsing
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/caverlee-2011/caverlee-2011.zip" -OutFile "data\raw\caverlee-2011.zip" -UseBasicParsing
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/varol-2017/varol-2017.dat.gz" -OutFile "data\raw\varol-2017.dat.gz" -UseBasicParsing
```

```bash
# bash/macOS
mkdir -p data/raw
curl -L -o data/raw/cresci-2017.csv.zip "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2017/cresci-2017.csv.zip"
curl -L -o data/raw/caverlee-2011.zip "https://botometer.osome.iu.edu/bot-repository/datasets/caverlee-2011/caverlee-2011.zip"
curl -L -o data/raw/varol-2017.dat.gz "https://botometer.osome.iu.edu/bot-repository/datasets/varol-2017/varol-2017.dat.gz"
```

---

### Tier 2 — Request-Access Datasets (email required)

#### TwiBot-20

> **Access:** Email `shangbin@cs.washington.edu` from an institutional address. State your institution, advisor, and use case.  
> **GitHub:** https://github.com/BunsenFeng/TwiBot-20

TwiBot-20 contains ~230k accounts across politics, business, entertainment, and sports domains. Each user object includes profile metadata, up to 200 recent tweets, follow neighbor lists, and a bot/human label.

After receiving access, place these files into `data/raw/twibot-20/`:
```
data/raw/twibot-20/
├── train.json
├── dev.json
├── test.json
└── support.json   (optional — unlabelled users for graph expansion)
```

**JSON structure per user:**
```json
{
  "ID": "12345678",
  "label": "1",
  "profile": { "followers_count": 50, "friends_count": 5000, ... },
  "tweet": [ { "full_text": "...", "retweet_count": 3 }, ... ],
  "neighbor": { "following": ["111", "222"], "follower": ["333"] }
}
```

---

#### TwiBot-22

> **Access:** Email `shangbin@cs.washington.edu` from an institutional address. State your institution, advisor, and use case.  
> **GitHub:** https://github.com/LuoUndergradXJTU/TwiBot-22  
> **Direct link (once access granted):** https://drive.google.com/drive/folders/1YwiOUwtl8pCd2GD97Q_WEzwEUtSPoxFs

TwiBot-22 is the largest public Twitter bot detection benchmark (~1M users, ~170k labeled). It uses a multi-file schema.

After receiving access, place these files into `data/raw/twibot-22/`:
```
data/raw/twibot-22/
├── user.json        (user profiles)
├── label.csv        (id, label)
├── edge.csv         (source_id, relation, target_id)
└── split.csv        (id, split: train/val/test)
```

---

### Tier 3 — Kaggle (requires free Kaggle account)

> **Dataset:** Twitter Bots Accounts  
> **URL:** https://www.kaggle.com/datasets/davidmartngutierrez/twitter-bots-accounts  
> **Kaggle slug:** `davidmartngutierrez/twitter-bots-accounts`

#### Option A — Kaggle CLI (recommended)
```bash
pip install kaggle
# Place your kaggle.json API token at ~/.kaggle/kaggle.json
kaggle datasets download -d davidmartngutierrez/twitter-bots-accounts
mkdir -p data/raw/kaggle-twitter-bot
unzip twitter-bots-accounts.zip -d data/raw/kaggle-twitter-bot/
```

#### Option B — Manual browser download
1. Go to https://www.kaggle.com/datasets/davidmartngutierrez/twitter-bots-accounts
2. Click **Download** → extract ZIP into `data/raw/kaggle-twitter-bot/`

Expected result:
```
data/raw/kaggle-twitter-bot/
└── twitter_human_bots_dataset.csv
```

---

### Final Expected Data Directory Structure

```
data/raw/
├── cresci-2017.csv.zip          ← IU Bot Repository (direct download)
├── caverlee-2011.zip            ← IU Bot Repository (direct download)
├── varol-2017.dat.gz            ← IU Bot Repository (direct download)
├── twibot-20/                   ← Request access (email authors)
│   ├── train.json
│   ├── dev.json
│   ├── test.json
│   └── support.json
├── twibot-22/                   ← Request access (email authors)
│   ├── user.json
│   ├── label.csv
│   ├── edge.csv
│   └── split.csv
└── kaggle-twitter-bot/          ← Kaggle (free account required)
    └── twitter_human_bots_dataset.csv
```

> **Note:** `data/raw/` is `.gitignore`d — dataset files are never committed to this repository.

---

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** `networkx`, `python-louvain`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `requests`, `tqdm`, `pyvis`, `livereload`

---

## Project Structure

```
FinalProjectCECS427/
├── run_analysis.py           ← Main end-to-end pipeline runner
├── start_interactive.sh      ← Live-reloading dev server for the HTML graph
├── requirements.txt
├── data/
│   ├── raw/                  ← Downloaded dataset files (git-ignored)
│   ├── cache/                ← Pickled analysis state (git-ignored)
│   └── figures/              ← Generated plots + interactive HTML
├── scripts/
│   ├── regen_html.py         ← Re-render interactive HTML from cache
│   └── serve_live.py         ← livereload server (watches src/ + cache/)
└── src/
    ├── __init__.py
    ├── data_loader.py        ← Parsers for all 5 datasets + edge extractors
    ├── graph_builder.py      ← Build directed NetworkX DiGraph
    ├── centrality.py         ← Degree, betweenness, clustering metrics
    ├── community.py          ← Louvain community detection
    ├── link_analysis.py      ← PageRank + HITS
    ├── bot_detector.py       ← ML classifier + cross-validation
    ├── visualize.py          ← 7 publication-quality figures
    └── interactive_graph.py  ← Interactive HTML follow-graph (pyvis)
```

---

## Usage

### Full analysis (all available datasets)
```bash
python run_analysis.py
```

### Single dataset runs
```bash
python run_analysis.py --dataset varol      # Quick smoke test (~30 sec)
python run_analysis.py --dataset cresci     # IU primary dataset
python run_analysis.py --dataset caverlee   # IU secondary dataset
python run_analysis.py --dataset twibot20   # TwiBot-20 (requires access)
python run_analysis.py --dataset twibot22   # TwiBot-22 (requires access)
python run_analysis.py --dataset kaggle     # Kaggle dataset
```

### Cross-dataset generalization test
```bash
python run_analysis.py --dataset cresci --max-nodes 5000 --cross-validate-on-caverlee
```

### Interactive HTML graph

After any successful `run_analysis.py` run, the analysis state is pickled to `data/cache/<dataset>.pkl`. Start a live-reloading dev server to explore it:

```bash
./start_interactive.sh                         # port 8000, dataset cresci
./start_interactive.sh 8080                    # custom port
./start_interactive.sh 8000 cresci             # custom port + dataset
./start_interactive.sh 8000 cresci 3 400       # + min_degree + max_nodes
```

Open `http://localhost:8000/<dataset>/interactive.html`. Edits to `src/interactive_graph.py` (or the cache) trigger an automatic re-render and browser refresh.

The visualization shows:
- **Robot icon (red) = bot**, **person icon (blue) = human**, square = unlabeled
- **Wedge color** = community (pie-slice layout, sized by community size)
- **Node size** = degree (toggle to PageRank / betweenness / in-/out-degree via dropdown)
- **Hover** any node for tooltip with PageRank, betweenness, hub/authority, clustering
- **Click** a node to highlight its neighbors and pin a detail panel (bottom-left)

If the cache is missing, the script prints the exact `run_analysis.py` command to run first.

### CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | `all` | `all`, `cresci`, `caverlee`, `varol`, `twibot20`, `twibot22`, `kaggle` |
| `--max-nodes` | `5000` | Subsample graph (0 = no limit) |
| `--betweenness-k` | `500` | Approximation samples for betweenness centrality |
| `--skip-classifier` | off | Skip ML training step |
| `--skip-viz` | off | Skip figure generation |
| `--cross-validate-on-caverlee` | off | Train on cresci, test on caverlee |

---

## Analysis Pipeline

### Step 1 — Data Loading (`src/data_loader.py`)
Parses all five datasets into a unified DataFrame:
```
user_id | label (0=human, 1=bot) | followers_count | friends_count | statuses_count | account_age_days | ...
```
Each dataset loader handles its own format (ZIP/CSV, JSON, `.dat.gz`) and normalizes column names, timestamps, and boolean flags. The pipeline runs on whichever datasets are present — missing datasets are skipped with a warning.

### Step 2 — Graph Construction (`src/graph_builder.py`)
Builds a directed `networkx.DiGraph`:
- **Nodes** = Twitter accounts with all metadata as attributes
- **Edges** = real follow relationships from dataset edge files (TwiBot-20 neighbor lists, TwiBot-22 edge.csv, cresci/caverlee follower files)
- If no real edges are available, a structurally-realistic synthetic graph is generated

### Step 3 — Centrality Analysis (`src/centrality.py`)
Computes per-node: degree centrality, in/out-degree, betweenness (k-sample approximation), and clustering coefficient. **Expected finding:** Bots have high out-degree (mass following) and near-zero clustering.

### Step 4 — Community Detection (`src/community.py`)
Louvain community detection on the undirected projection. Reports bot-fraction per community, modularity score, and flags bot-majority clusters (>50% bots). **Expected finding:** Dense bot-majority clusters with 80–95% bot membership.

### Step 5 — Link Analysis (`src/link_analysis.py`)
- **PageRank** — bots mutually link to inflate each other's scores
- **HITS** — hub bots point to authority bot accounts; splits the coordinated network into amplifiers and targets

### Step 6 — Bot Detection Classifier (`src/bot_detector.py`)
Feature vector per node: account metadata (follower/friend counts, tweet count, account age, profile flags) + derived ratios (follower/friend ratio, tweets/day). Graph metrics are still computed for analysis and visualization, but are not fed into the ML models.

Models: **Logistic Regression** (baseline) + **Random Forest** (primary, 200 trees).

Evaluation protocol:
1. **80/20 stratified split** of labeled nodes into train and holdout sets.
2. **5-fold stratified cross-validation** on the 80% train set (precision, recall, F1, ROC-AUC).
3. Train final Random Forest on the full 80% train set, then **evaluate once on the untouched 20% holdout** for an unbiased generalisation estimate.

### Step 6b — Cross-dataset Evaluation (optional)
Enabled with `--cross-validate-on-caverlee`. After training on the primary dataset, rebuilds the graph-analysis pipeline on caverlee-2011 and evaluates the metadata-only classifier on caverlee account records. Tests whether features learned on one dataset transfer to a different sampling era and labelling scheme.

### Step 6c — Cache Intermediates
Pickles `G`, `cent_df`, `link_df`, `partition`, `comm_stats`, and `fi_df` to `data/cache/<dataset>.pkl`. This avoids re-running the full pipeline every time you want to re-render the interactive HTML — `scripts/regen_html.py` and `start_interactive.sh` read from this cache.

### Step 7 — Visualisation (`src/visualize.py`)
Generates the static figures below in `data/figures/<dataset>/`. The interactive HTML (`interactive.html`) is also produced here, but can be re-rendered independently from the cache via `scripts/regen_html.py` (invoked automatically by `start_interactive.sh` on file change — see *Interactive HTML graph* above).

| Figure | Description |
|--------|-------------|
| `degree_distribution.png` | Log-log degree plot — checks for power-law |
| `centrality_boxplots.png` | Boxplots of all centrality metrics by bot/human |
| `pagerank_distribution.png` | PageRank score histogram + KDE: bots vs. humans |
| `hits_distribution.png` | Hub and authority score KDE: bots vs. humans |
| `community_detection.png` | Network graph coloured by community + bot label |
| `subgraph_bot_vs_human.png` | Side-by-side: densest bot cluster vs. human cluster |
| `feature_importance.png` | Random Forest feature importance bar chart for metadata-only ML features |
| `interactive.html` | Interactive pyvis graph (see *Interactive HTML graph* above) |

---

## Results Summary (varol-2017 smoke test)

| Metric | Value |
|--------|-------|
| Nodes | 2,573 (826 bots, 1,747 humans) |
| Communities detected | 3 |
| Bot-majority communities | 2 (93–94% bot membership) |
| Classifier F1 | 1.00 (on synthetic graph — expected) |
| Top predictive features | hub_score, out_degree, degree_centrality |

---

## Proposed Detection Strategies

1. **Structural flagging** — Accounts with high out-degree, low clustering, high hub score, and bot-majority community membership → automatic review queue.
2. **PageRank dampening** — Reduce amplification weight of accounts in identified bot clusters so their retweeting has diminished platform promotion.
3. **Community-level takedown** — When a community exceeds a bot-fraction threshold (e.g., >70%), apply coordinated suspension rather than individual removals — disrupts the network topology rather than just removing leaf nodes.

---

## Ethical Considerations

- All datasets used under their published research licenses.
- No live Twitter API calls are made; no new user data is collected.
- False positives are a real risk — legitimate power users (news bots, schedulers) may share structural signatures. Human review must precede any enforcement action.
- Any real-world deployment should be transparent and include an appeals mechanism.

---

## References

1. Cresci, S. et al. (2017). *The Paradigm-Shift of Social Spambots*. WWW '17 Companion.
2. Lee, K. et al. (2011). *Seven Months with the Devils: A Long-Term Study of Content Polluters on Twitter*. ICWSM.
3. Varol, O. et al. (2017). *Online Human-Bot Interactions: Detection, Estimation, and Characterization*. ICWSM.
4. Feng, S. et al. (2021). *TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark*. CIKM 2021.
5. Feng, S. et al. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection*. NeurIPS 2022 Datasets & Benchmarks.
6. Martín Gutiérrez, D. (2021). *Twitter Bots Accounts*. Kaggle Dataset.
7. Page, L. et al. (1999). *The PageRank Citation Ranking: Bringing Order to the Web*. Stanford Technical Report.
8. Kleinberg, J. (1999). *Authoritative Sources in a Hyperlinked Environment*. JACM 46(5).
