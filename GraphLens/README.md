# GraphLens — Explainable recommendation engine

**Personalized graph ranking × collaborative filtering × reproducible evaluation**

GraphLens is an offline educational resource recommendation workbench. It generates a fictional course catalog and simulated learner interactions, learns from earlier sessions, ranks eligible resources while excluding the learner’s training history, and explains recommendations in a browser dashboard. It is an AI-assisted portfolio prototype, not a deployed learning platform, real customer system, or individualized educational assessment.

## Why this project

Modern recommendation systems must balance relevance, personalization, catalog coverage, cold starts, and explainability. GraphLens implements and compares five ranking methods against the same chronological test split rather than presenting a single model without a baseline.

| Component | Implementation |
| --- | --- |
| Dataset | Deterministic synthetic learner-resource simulator with topic clusters, level progression, formats, and stochastic resource selection |
| Graph algorithm | Sparse personalized PageRank over learner, resource and topic nodes |
| ML | Train-only truncated SVD on implicit interaction matrix for latent collaborative filtering |
| Baselines | Global popularity and content-profile similarity |
| Hybrid | Normalized graph, collaborative, content and popularity scores |
| Evaluation | Global chronological holdout; P@K, R@K, NDCG@K, MRR@K, hit rate, catalog coverage |
| Delivery | FastAPI endpoints, responsive HTML/CSS/JS dashboard, CLI, automated regression tests |

No API keys, external services or personal data are required. Dependencies use their own licenses.

## Quick start

Python 3.11+ recommended. Run from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m graphlens serve --port 8765
```

Open **http://127.0.0.1:8765/** and select a fictional learner, preferred topics, ranking method and level. The evaluation panel compares all methods. The API schema is available at **http://127.0.0.1:8765/docs**.

The service binds only to localhost. This is not a multi-tenant or authenticated system; do not expose it as-is to the internet.

### CLI examples

```bash
# Reproducible synthetic data (not committed to keep repo intentionally small)
python -m graphlens generate --out /tmp/catalog.json

# Known learner, excluding previously observed training interactions
python -m graphlens recommend --user L013 --method hybrid --k 5

# Cold start, no interaction history needed
python -m graphlens recommend --topic "Machine Learning" --topic Statistics --level intermediate

# Generate deterministic holdout evaluation and in-process benchmark
python -m graphlens evaluate --k 10 --out artifacts/evaluation.json
python -m graphlens.benchmark artifacts/benchmark.json

# Change the dataset before the command
python -m graphlens --seed 17 --users 80 --catalog 120 --sessions 12 --cutoff 9 evaluate --k 8
```

The dataset generator is deterministic for a fixed configuration. Each synthetic learner chooses one unique resource per session. Choices arise from latent topic affinities, quality, format preference and simulated progression; those hidden simulator variables are **never supplied to the rankers**.

## Architecture

```
   deterministic generator ──────────► fictional catalog metadata
            │                                   │
            ├─ sessions 0–11 ─► train events ───┤
            │                    │              │
            │           learner/resource matrix │
            │                    │              │
            │                    ├── truncated SVD
            │                    └── weighted sparse graph ◄─ concepts
            │                                   │
            │                         personalized PageRank
            │                                   │
            │                 content / popularity / hybrid
            │                                   │
            └─ sessions 12–15 ─► heldout evaluator ◄─ ranking
                                                │
                                   CLI · FastAPI · browser
```

### 1. Heterogeneous graph

A graph contains a node for each learner, resource and concept. Learner-resource edges indicate an observed interaction; resource-concept edges use normalized tag weights. The graph is undirected and weighted. Normalize outgoing edge weights into column-stochastic transition matrix (T); missing columns are dangling nodes.

Starting from restart distribution (r), iterate:

```
p(t+1) = α [T p(t) + dangling_mass(p(t)) r] + (1−α) r
α = 0.82
```

Converge when L1 change < 1e-9 or after 150 iterations, then rank unseen resource nodes by mass. Known learners seed their own nodes; selected topics supply additional restart mass. Sparse CSR storage avoids constructing a dense square transition matrix. The per-iteration matrix-vector product is O(edges).

### 2. Collaborative filtering

Construct binary matrix (R) from **training interactions only**, with learner rows and resource columns. Truncated randomized SVD approximates (R ≈ UΣVᵀ), using up to 16 latent components and fixed random seed. A dot product between the learner factor and each item factor supplies a collaborative ranking signal. This is low-rank implicit interaction reconstruction, not an explicit rating prediction or deep neural network.

### 3. Content and popularity

A content profile is the normalized mean of tags from historical resources, optionally adjusted toward selected topics. Cosine-style similarity compares that profile to normalized resource tag vectors. Global popularity counts only training interactions. Both are useful baselines without learning latent factors.

### 4. Hybrid and cold start

Min-max normalize the scores per request (constant vectors become zero), then combine:

```text
Known learner:
0.42 · graph + 0.38 · collaborative + 0.18 · content + 0.02 · popularity

Cold start with topics:
0.65 · content + 0.20 · graph + 0.15 · popularity

Cold start without topics:
popularity
```

These weights are illustrative heuristics, not learned against a validation set. In cold-start collaborative-only mode, the fallback is topic similarity with popularity-weighting, or popularity with no topics. All methods use popularity when neither history nor topic preferences exist. Previously interacted-with items are excluded; optional level filter constrains candidates; ties are ordered by stable resource ID. Scores are comparative signals, not calibrated probabilities.

### 5. Reasons

Recommendations annotate topic matches, catalog popularity, related resources from training history, and the inclusion of collaborative / graph features. These are traceable contextual explanations. They are **not a proof of causal influence** or an attribution of individual contribution. A future version could quantify graph-path contributions and feature-level counterfactuals.

## Actual evaluation

Default configuration: seed 42, 120 fictional learners, 180 fictional resources, 16 sessions. Train sessions 0–11 (1,440 events), holdout 12–15 (480 events). All rankers fit training only; model parameters are fixed prior to evaluation. Metrics use the same eligible set, remove train interactions, and macro-average over learners with test events. Relevant resources are exactly the later observed events. Other items are unobserved, not known negatives.

**Default run at K=10** — see [artifacts/evaluation.json](artifacts/evaluation.json).

| Method | Precision | Recall | NDCG | MRR | Hit rate | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | .03583 | .08958 | .06974 | .12298 | .32500 | .08333 |
| Content | .17750 | .44375 | .33046 | .42226 | .90833 | .87222 |
| Graph | .18917 | .47292 | .36006 | .44321 | .94167 | .73333 |
| Collaborative | .17417 | .43542 | .36274 | .48281 | .82500 | .95556 |
| Hybrid | **.21000** | **.52500** | **.41722** | **.52062** | .92500 | **.96111** |

Precision counts relevant top-K items divided by K; recall uses relevant heldout count; NDCG discounts lower-ranked matches and normalizes against the ideal list; MRR is reciprocal rank of the first match; coverage is the fraction of catalog items surfaced by any learner.

The hybrid ranks more heldout resources on this fixed simulator than the individual components and popularity baseline. Graph has the highest hit rate; collaborative has strong coverage. The synthetic simulator intentionally includes shared topics and affinity, favoring personalization. One simulation seed is not an independent generalization benchmark. There are no statistically significant or real-world performance claims.

The machine-specific [benchmark output](artifacts/benchmark.json) measures the model fit and sequential in-process top-10 ranking, not HTTP throughput, load testing, or production latency.

## API

| Endpoint | Purpose |
|---|---|
| GET `/v1/health` | Configuration and readiness |
| GET `/v1/options` | Synthetic learner IDs, available topics, methods and levels |
| GET `/v1/catalog?topic=Python&limit=20&offset=0` | Paginated fictional catalog |
| GET `/v1/users/L000/history` | Training history, not heldout interactions |
| POST `/v1/recommend` | Known learner or cold start resource ranking |
| GET `/v1/evaluation` | Actual seeded chronological holdout summary |

Example request:

```bash
curl -s http://127.0.0.1:8765/v1/recommend   -H 'content-type: application/json'   -d '{"user":"L000","topics":["C++"],"method":"hybrid","k":5}'
```

Responses include rank score, tags, duration, level, and reason strings. Unknown fictional learner IDs return 404; invalid methods/topics/levels/limits return 422. No request body or activity log is stored; server logs may contain request paths on the local machine.

## Verification

```bash
python -m unittest discover -s tests -v
node --check static/app.js
```

25 automated tests cover reproducible generation, dataset integrity and roundtrip, chronological split, PageRank convergence/closed-form cases, dangling nodes, stochastic columns, no train/test leakage, unseen filtering, cold start, score ordering, deterministic SVD, API response/error handling, and a subprocess CLI entry point. TestClient checks the actual API and static route responses. Javascript syntax was checked. A visual cross-browser UI test was not performed.

## Limitations & next steps

- Synthetic implicit-feedback events cannot estimate real educational value, user satisfaction, or retention.
- This experiment does not measure causal impact, fairness across populations, or exposure/position bias.
- No independent validation-set tuning, real-world data, or deployment/security assessment.
- Topic tags are curated synthetic labels, not semantic embeddings. SVD ignores explicit session recency and item availability.
- The local service fits in memory at startup; scaling needs incremental indexing, cached rank scoring, approximate nearest-neighbor candidate generation, authenticated request handling, privacy review, and load testing.
- PageRank provides a structural signal; a diverse real-world recommender should evaluate exposure, novelty, calibration, cold-start transfer, and incomplete feedback.

## Interview walkthrough

1. Run the CLI and explain why training history must be excluded from recommendations.
2. Compare popularity vs personalized PageRank; illustrate learner → resource → concept → resource paths.
3. Explain why truncated SVD is collaborative rather than content-based and where implicit feedback introduces bias.
4. Select a new learner's topic and show how cold-start scoring works without using historical interactions.
5. Inspect NDCG and hit rate and describe their tradeoff against catalog coverage.
6. Discuss how to test on independent datasets and why synthetic metrics must not be advertised as real-world evidence.
