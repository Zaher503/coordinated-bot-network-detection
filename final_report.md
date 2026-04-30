# Detection of Coordinated Twitter Bot Networks: A Multi-Layered Graph Analysis Approach

**Authors:** [Group Members]  
**Course:** CECS 427 — Social Network Analysis  
**Institution:** California State University, Long Beach  

---

## Abstract

This report investigates the detection of coordinated bot networks on Twitter, a critical challenge in mitigating online misinformation and discourse manipulation. By modeling Twitter as a directed graph, we apply fundamental social network analysis concepts, including degree and betweenness centrality, PageRank, HITS (Hubs and Authorities), and Louvain community detection. Our approach combines this structural analysis with a separate metadata-based machine learning pipeline using Random Forest and Logistic Regression classifiers. Evaluated across five benchmark datasets, our methodology demonstrates that structural signatures—specifically high out-degree, near-zero clustering coefficients, and involvement in dense bot-majority clusters—are highly predictive of automated behavior. We propose several mitigation strategies, including community-level suspension and PageRank-based dampening, to disrupt the topology of coordinated bot networks.

## 1. Introduction

### 1.1 Motivation
Social media platforms, particularly Twitter, have become primary battlegrounds for information warfare. Automated "bot" accounts are frequently deployed in coordinated clusters to amplify specific narratives, harass individuals, or skew public perception of political and social events. The collective power of these bots lies not in their individual actions, but in their coordinated structural influence. Understanding how these networks are organized is essential for preserving the integrity of digital public squares.

### 1.2 Problem Statement
The primary challenge in bot detection is distinguishing between legitimate high-activity users (e.g., news bots or power users) and malicious coordinated networks. Traditional content-based analysis (looking at tweet text) is increasingly circumvented by sophisticated LLM-generated content. Therefore, this project shifts the focus to **structural analysis**. The problem is modeled as identifying subgraphs within the global Twitter follow-graph that exhibit abnormal degree distributions, inflated authority scores through mutual linking, and high modularity in coordinated clusters.

## 2. Notation / Model

We model the Twitter network as a directed graph $G = (V, E)$, where:
- **$V$ (Nodes):** Represent individual Twitter accounts. Each account has associated metadata such as follower count, friend count, and account age.
- **$E$ (Edges):** Represent the "follow" relationship. A directed edge $(u, v) \in E$ exists if user $u$ follows user $v$.

### 2.1 Course Concepts Applied
The project utilizes several core concepts from CECS 427 to analyze the social graph:

*   **Directed Networks and Degree Centrality:** We analyze in-degree (popularity) and out-degree (social reach). Bots often exhibit an unnaturally high out-degree to in-degree ratio, characteristic of mass-following behavior.
*   **Clustering Coefficient:** In human social networks, "friends of friends" are likely to be friends (high clustering). In contrast, coordinated bot networks often show near-zero clustering coefficients as they focus on following "targets" or mutual inflation rather than forming organic social triangles.
*   **Betweenness Centrality:** This identifies nodes that act as bridges between different regions of the graph. Broker bots use high betweenness to facilitate the diffusion of misinformation across otherwise disconnected communities.
*   **Link Analysis (PageRank & HITS):**
    *   **PageRank** is used to identify accounts whose authority is artificially inflated by "link farms" or bot rings.
    *   **HITS** (Hubs and Authorities) identifies "Hub" bots that point to many "Authority" targets, revealing the hierarchical structure of coordination.
*   **Community Detection (Louvain):** We use the Louvain algorithm to partition the graph into communities. Coordinated bot networks appear as communities with an abnormally high "bot-fraction"—often exceeding 90%.

## 3. Proposed Solution

Our solution implements an end-to-end analysis pipeline consisting of the following layers:

### 3.1 Structural and Link Analysis Layer
We compute a suite of graph metrics for every node in the network. This includes local metrics (Degree, Clustering) and global importance scores (PageRank, HITS). This layer identifies the "structural signature" of an account, which is more difficult for bot operators to spoof than tweet content.

### 3.2 Community Detection Layer
Using the Louvain method, we identify clusters of accounts with high internal link density. We then calculate a "Bot Density" score for each community. Communities that cross a certain threshold (e.g., 70% labeled bots) are flagged as coordinated clusters. This allows us to move from individual account detection to **cluster-level detection**.

### 3.3 Machine Learning Classification
We use account metadata and derived behavioral ratios (e.g., account age, follower/friend balance, tweet frequency) to train a **Random Forest classifier**. The forest of decision trees captures non-linear interactions between these profile-level features while the graph pipeline remains a separate analysis layer for interpreting coordination patterns.

### 3.4 Mitigation Strategies
Based on our analysis, we propose three tactical solutions:
1.  **Community-Level Takedown:** Rather than suspending individual accounts, platforms should target the topology by suspending entire coordinated clusters identified via community detection.
2.  **PageRank-Based Weighting:** Dampen the "amplification weight" of retweets and likes originating from identified bot clusters, effectively silencing their impact on the platform's trending algorithms.
3.  **Structural Flagging:** Accounts exhibiting structural signatures of bots (low clustering + high out-degree) should be placed in an automated review queue for "proof-of-humanity" challenges.

## 4. Conclusion and Future Work

### 4.1 Conclusion
This project demonstrates that coordinated bot networks leave distinct structural footprints in the social graph. By applying concepts of centrality, link analysis, and community detection, we can identify these networks with high precision. Our Random Forest model uses account metadata and derived activity ratios for classification, while the graph analysis provides the structural context needed to understand coordinated behavior. The results underscore that combining lightweight account-level signals with explicit network analysis is a practical alternative to content-heavy detection, especially as generative AI makes text-based detection increasingly unreliable.

### 4.2 Future Work
Future iterations of this research could integrate:
*   **Temporal Cascades:** Modeling the *diffusion* of information over time (SIR/SIS models) to identify the specific accounts that initiate "information epidemics."
*   **Stochastic Block Models:** Using more advanced probabilistic models to identify hidden roles within bot networks beyond Hubs and Authorities.
*   **Multimodal Fusion:** Combining the structural graph features with lightweight NLP features to capture the "intent" behind the coordination.

---

### References

1.  Cresci, S., et al. (2017). *The Paradigm-Shift of Social Spambots*. WWW '17.
2.  Varol, O., et al. (2017). *Online Human-Bot Interactions*. ICWSM.
3.  Feng, S., et al. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection*. NeurIPS.
4.  Page, L., et al. (1999). *The PageRank Citation Ranking*. Stanford.
5.  Kleinberg, J. (1999). *Authoritative Sources in a Hyperlinked Environment*. JACM.
