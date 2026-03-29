# CECS 427 Final Project — Twitter Bot Detection

## Overview
Detect coordinated Twitter bot networks using graph-theoretic and network analysis techniques applied to publicly available labeled datasets.

## Datasets (`data/raw/`)

| File | Size | Description |
|------|------|-------------|
| `cresci-2017.csv.zip` | 444 MB | Genuine accounts + social spambots, annotated. **Primary dataset.** |
| `caverlee-2011.zip` | 251 MB | 22k content polluters + 19k legitimate users with tweets (2009–2010). |
| `varol-2017.dat.gz` | 15 KB | 2,573 annotated account IDs only (no tweet content). Good for label augmentation. |

All from [Indiana University Bot Repository](https://botometer.osome.iu.edu/bot-repository/).

### Download Commands

```bash
mkdir -p data/raw
curl -L -o data/raw/cresci-2017.csv.zip "https://botometer.osome.iu.edu/bot-repository/datasets/cresci-2017/cresci-2017.csv.zip"
curl -L -o data/raw/caverlee-2011.zip "https://botometer.osome.iu.edu/bot-repository/datasets/caverlee-2011/caverlee-2011.zip"
curl -L -o data/raw/varol-2017.dat.gz "https://botometer.osome.iu.edu/bot-repository/datasets/varol-2017/varol-2017.dat.gz"
```

---

## What Needs to Be Done

### 1. Data Loading (`src/data_loader.py`)
- Unzip and parse cresci-2017 CSVs there are multiple sub-datasets (genuine accounts, social spambots, traditional spambots, fake followers)
- Parse caverlee-2011 — contains separate content polluter and legitimate user files with tweet data
- Parse varol-2017 — simple `.dat` file of account IDs + labels
- Normalize all into a common format: `(user_id, label, features_dict)`

### 2. Graph Construction (`src/graph_builder.py`)
- Build a directed `networkx.DiGraph` where nodes = accounts, edges = follows/mentions/retweets
- cresci-2017 and caverlee-2011 include follower/friend lists — use these as edges
- Attach node attributes: bot label, account metadata (followers count, friends count, tweet count, account age)

### 3. Centrality Analysis (`src/centrality.py`)
- Compute per node: degree centrality, in-degree, out-degree, betweenness centrality, clustering coefficient
- Compare distributions between bot and human nodes (plot histograms, box plots)
- Expected finding: bots have high out-degree (mass following), low clustering

### 4. Community Detection (`src/community.py`)
- Run Louvain community detection (`python-louvain` library)
- Measure what fraction of each community is bots — look for bot-majority clusters
- Compute modularity score
- Visualize communities with bot/human coloring

### 5. Link Analysis (`src/link_analysis.py`)
- Run PageRank — check if bots mutually inflate each other's scores
- Run HITS (hubs/authorities) — coordinated bots act as hubs pointing to authority bot accounts
- Plot PageRank score distributions: bots vs. humans

### 6. Bot Detection Classifier (`src/bot_detector.py`)
- Feature vector per node: degree centrality, betweenness, clustering coeff, PageRank, HITS hub/auth score, community bot-fraction, account metadata features
- Train logistic regression + random forest (sklearn) on cresci-2017 labels
- Evaluate: precision, recall, F1, ROC-AUC
- Cross-validate on caverlee-2011 to test generalization

### 7. Visualization (`src/visualize.py`)
- Degree distribution log-log plot (check for power-law)
- Subgraph visualization of a bot cluster vs. a human cluster
- PageRank distribution comparison
- Community detection result colored by bot fraction
- Feature importance bar chart from random forest

### 8. Notebook (`notebooks/analysis.ipynb`)
- End-to-end walkthrough: load → build graph → compute metrics → detect → visualize
- Pull figures from here for the report

---

## File Structure to Create

```
src/
├── data_loader.py
├── graph_builder.py
├── centrality.py
├── community.py
├── link_analysis.py
├── bot_detector.py
└── visualize.py
notebooks/
└── analysis.ipynb
requirements.txt
```

## Dependencies
```
networkx
python-louvain
scikit-learn
pandas
numpy
matplotlib
seaborn
jupyter
```

---

## Priority Order
1. `data_loader.py` — nothing works without parsed data
2. `graph_builder.py` — graph is the foundation of all analysis
3. `centrality.py` + `link_analysis.py` — core course concepts
4. `community.py` — coordinated bot cluster detection
5. `bot_detector.py` — tie everything together into a classifier
6. `visualize.py` + notebook — figures for the report
