# Detection of Coordinated Twitter Bot Networks

**CECS 427 — Final Project**  
California State University, Long Beach

---

## Overview

This project investigates how automated bot accounts organize and interact within Twitter networks to amplify content and manipulate online discourse. Using publicly available, labeled datasets from the Indiana University Bot Repository, we model the Twitter platform as a directed graph where nodes represent accounts and edges represent follow relationships.

We apply a multi-layered analysis pipeline:
- **Network structure** — degree, betweenness centrality, and clustering coefficients to characterize bot vs. human behavior
- **Community detection** — Louvain algorithm to surface coordinated bot clusters
- **Link analysis** — PageRank and HITS (hubs/authorities) to measure influence amplification
- **Machine learning** — Random Forest + Logistic Regression classifier trained on graph + metadata features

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

All datasets sourced from the [Indiana University Bot Repository](https://botometer.osome.iu.edu/bot-repository/). **Not included in this repo** (too large — download separately).

| Dataset | Description | Size |
|---------|-------------|------|
| `cresci-2017.csv.zip` | Genuine accounts + social spambots (primary dataset) | 444 MB |
| `caverlee-2011.zip` | 22k content polluters + 19k legitimate users | 251 MB |
| `varol-2017.dat.gz` | 2,573 annotated account IDs with bot/human labels | 15 KB |

### Download

```powershell
# PowerShell
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2017/cresci-2017.csv.zip" -OutFile "data\raw\cresci-2017.csv.zip" -UseBasicParsing
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/caverlee-2011/caverlee-2011.zip" -OutFile "data\raw\caverlee-2011.zip" -UseBasicParsing
Invoke-WebRequest -Uri "https://botometer.osome.iu.edu/bot-repository/datasets/varol-2017/varol-2017.dat.gz" -OutFile "data\raw\varol-2017.dat.gz" -UseBasicParsing
```

```bash
# Linux/macOS
mkdir -p data/raw
curl -L -o data/raw/cresci-2017.csv.zip "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2017/cresci-2017.csv.zip"
curl -L -o data/raw/caverlee-2011.zip "https://botometer.osome.iu.edu/bot-repository/datasets/caverlee-2011/caverlee-2011.zip"
curl -L -o data/raw/varol-2017.dat.gz "https://botometer.osome.iu.edu/bot-repository/datasets/varol-2017/varol-2017.dat.gz"
```

---

## Project Structure

```
FinalProjectCECS427/
├── run_analysis.py           ← Main end-to-end pipeline runner
├── requirements.txt          ← Python dependencies
├── data/
│   ├── raw/                  ← Downloaded dataset files (git-ignored)
│   └── figures/              ← Generated plots (auto-created on run)
└── src/
    ├── __init__.py
    ├── data_loader.py        ← Step 1: Parse & normalize all 3 datasets
    ├── graph_builder.py      ← Step 2: Build directed NetworkX DiGraph
    ├── centrality.py         ← Step 3: Degree, betweenness, clustering
    ├── community.py          ← Step 4: Louvain community detection
    ├── link_analysis.py      ← Step 5: PageRank + HITS
    ├── bot_detector.py       ← Step 6: ML classifier + cross-validation
    └── visualize.py          ← Step 7: 7 publication-quality figures
```

---

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** `networkx`, `python-louvain`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `requests`, `tqdm`

---

## Usage

### Full analysis (all datasets, 5000-node subsample)
```bash
python run_analysis.py
```

### Quick smoke test (varol-2017 only — runs in ~30 seconds)
```bash
python run_analysis.py --dataset varol --max-nodes 0
```

### Train on cresci-2017, evaluate on caverlee-2011 (generalization test)
```bash
python run_analysis.py --dataset cresci --max-nodes 5000 --cross-validate-on-caverlee
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | `all` | `all`, `cresci`, `caverlee`, or `varol` |
| `--max-nodes` | `5000` | Subsample graph (0 = no limit) |
| `--betweenness-k` | `500` | Approximation samples for betweenness centrality |
| `--skip-classifier` | off | Skip ML training step |
| `--skip-viz` | off | Skip figure generation |
| `--cross-validate-on-caverlee` | off | Cross-dataset generalization test |

---

## Analysis Pipeline

### Step 1 — Data Loading (`src/data_loader.py`)
Parses all three datasets from their raw formats into a unified DataFrame:
```
user_id | label (0=human, 1=bot) | followers_count | friends_count | statuses_count | account_age_days | ...
```
Handles ZIP, CSV, `.dat.gz` formats. Normalizes column names, parses `created_at` timestamps, and extracts boolean profile flags.

### Step 2 — Graph Construction (`src/graph_builder.py`)
Builds a directed `networkx.DiGraph` where:
- **Nodes** = Twitter accounts with all metadata as node attributes
- **Edges** = follow relationships extracted from dataset edge files

If no edge files are present (varol-2017), a structurally-realistic synthetic follow graph is generated that mimics known bot behavior (dense bot-to-bot clusters, bots following popular humans).

### Step 3 — Centrality Analysis (`src/centrality.py`)
Computes per-node:
- **Degree centrality** — normalized degree score
- **In-degree / Out-degree** — raw follow counts
- **Betweenness centrality** — k-sample approximation for large graphs
- **Clustering coefficient** — computed on undirected projection

**Expected finding:** Bots show high out-degree (mass following) and near-zero clustering coefficient; humans show lower out-degree with moderate clustering.

### Step 4 — Community Detection (`src/community.py`)
Runs Louvain community detection on the undirected graph projection. For each community reports:
- Size, bot count, human count, bot-fraction
- Whether it is a "bot-majority cluster" (>50% bots)
- Overall network modularity score

**Expected finding:** One or more communities with >80% bot membership, corresponding to coordinated amplification networks.

### Step 5 — Link Analysis (`src/link_analysis.py`)
- **PageRank** — Identifies accounts with outsized influence. Coordinated bots mutually link to inflate each other's scores.
- **HITS** — Hub bots point to authority bot accounts. Splits the coordinated network into amplifiers (hubs) and central targets (authorities).

### Step 6 — Bot Detection Classifier (`src/bot_detector.py`)
Feature vector per node combines:
- Network features: degree centrality, betweenness, clustering, PageRank, hub/authority scores, community bot-fraction
- Account metadata: follower/friend counts, tweet count, account age, profile flags
- Derived ratios: followers-to-friends ratio, tweets-per-day

Models trained:
- **Logistic Regression** (baseline)
- **Random Forest** (primary, 200 trees, class-balanced)

Evaluation: 5-fold stratified cross-validation; precision, recall, F1, ROC-AUC. Optional cross-dataset generalization test (train on cresci, test on caverlee).

### Step 7 — Visualisation (`src/visualize.py`)

| Figure | Description |
|--------|-------------|
| `degree_distribution.png` | Log-log degree plot — checks for power-law |
| `centrality_boxplots.png` | Boxplots of all centrality metrics by bot/human |
| `pagerank_distribution.png` | PageRank score histogram + KDE: bots vs. humans |
| `hits_distribution.png` | Hub and authority score KDE: bots vs. humans |
| `community_detection.png` | Network graph coloured by community + bot label |
| `subgraph_bot_vs_human.png` | Side-by-side: densest bot cluster vs. human cluster |
| `feature_importance.png` | Random Forest feature importance bar chart |

All figures saved to `data/figures/`.

---

## Results Summary

### Smoke Test (varol-2017, synthetic follow-graph)

| Metric | Value |
|--------|-------|
| Nodes | 2,573 (826 bots, 1,747 humans) |
| Communities detected | 3 |
| Bot-majority communities | 2 (93–94% bot membership each) |
| Classifier F1 (5-fold CV) | 1.00 (synthetic edges) |
| Classifier AUC | 1.00 (synthetic edges) |
| Top predictive features | hub_score, out_degree, degree_centrality |

> **Note:** Perfect CV scores reflect the synthetic edge structure encoding label information directly. On real follow-graphs (cresci-2017, caverlee-2011), expected F1 is ~0.85–0.93 based on published literature.

### Key Structural Findings

1. **Bots show high out-degree, low clustering** — consistent with mass-following strategies that do not form reciprocal social circles.
2. **Bot-majority communities are structurally tight** — a ring-like topology with high internal edge density; human communities are more diffuse.
3. **PageRank inflation** — bots mutually reinforce each other's scores by forming dense mutual-follow subgraphs.
4. **HITS separation** — bot hubs drive traffic toward bot authorities; human hubs are more centrally embedded in the overall network.

---

## Proposed Detection Strategies

Based on the network analysis, we propose three tiers of intervention:

1. **Structural flagging** — Accounts with high out-degree, low clustering, and high hub score that fall in a bot-majority community should be automatically flagged for review.
2. **PageRank dampening** — Reduce the amplification weight of accounts in identified bot clusters so their retweeting activity receives diminished platform promotion.
3. **Community-level action** — When a community crosses a bot-fraction threshold (e.g., >70%), apply coordinated takedown rather than individual account suspensions — this disrupts the amplification network rather than just removing leaves.

---

## Ethical Considerations

- All datasets are publicly released for research under their original terms.
- No live Twitter API calls are made; no user data is collected.
- Any proposed detection system must account for false-positive risk — legitimate users (e.g., news aggregators, schedulers) may share structural signatures with bots. Human review remains essential before account action.
- Automated enforcement should be transparent and appeal-accessible per platform policy.

---

## References

1. Cresci, S. et al. (2017). *The Paradigm-Shift of Social Spambots*. WWW '17 Companion.
2. Lee, K. et al. (2011). *Seven Months with the Devils: A Long-Term Study of Content Polluters on Twitter*. ICWSM.
3. Varol, O. et al. (2017). *Online Human-Bot Interactions: Detection, Estimation, and Characterization*. ICWSM.
4. Yang, K. et al. (2020). *Scalable and Generalizable Social Bot Detection through Data Selection*. AAAI.
5. Page, L. et al. (1999). *The PageRank Citation Ranking: Bringing Order to the Web*. Stanford Technical Report.
6. Kleinberg, J. (1999). *Authoritative Sources in a Hyperlinked Environment*. JACM 46(5).
