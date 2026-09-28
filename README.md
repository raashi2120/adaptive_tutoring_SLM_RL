# Adaptive tutoring state representation

This repository implements the KG + learner history → temporal learner state → local graph → GAT → fixed-size learner-state embedding stage. It ends at an embedding suitable for a later downstream component.

> This stage ends at learner-state representation using the KG and GAT. Qwen policy learning, tutoring action selection, reward modeling, PPO, and GRPO are implemented in a later stage.

## Supplied data and KG

`data/raw/` contains the supplied interaction JSONL and the train/validation/test learner-state JSONL files. The state files provide the reference schema and learner-level split. Their `prompt` field is intentionally dropped because it asks for tutoring intervention text; it is not a state feature or label. Any leftover copy of the previous Neo4j command-history text is unused and not required to run the pipeline.

The KG is loaded live from Neo4j Aura by `kg/neo4j_loader.py`. It reads Domain, Skill, Concept, and Problem nodes plus the explicit `CONTAINS`, `HAS_PROBLEM`, and `PREREQUISITE_OF` edges. It expects entity IDs in `id` (falling back to `name`) and the relationship directions shown in the existing graph. The `.env` file is present with blank values; fill `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`, and set `NEO4J_DATABASE` if needed. `.env` is ignored by Git; `.env.example` documents the keys. Credentials are never included in source or printed by the pipeline.

## Learner interactions and states

The interaction schema is validated against the actual file: learner/interaction/problem/concept/skill IDs, problem difficulty and question type, correctness, response time, attempt number, interaction order, and previous/updated mastery. No action field is added.

For learner `u`, state `S_t` is the state **after** interaction `t` and **before** the next tutoring decision. It includes only the ordered prefix through `t`; rolling accuracy and response time use the last five observed events, concept attempt count/mastery use only observed events, and explicit prerequisite mastery is the last observed mastery for that prerequisite. A prerequisite with no observed learner event gets configured mastery `0.0`, plus its unobserved interaction flag in node features. This conservative default is necessary because latent prerequisite mastery is unavailable in the interaction stream. The existing states can carry preinitialized mastery values that cannot be reconstructed from interactions without introducing untraceable information, so newly built states recompute values from the event prefix instead.

The representation-learning objective is separate from state construction: use the state after `t` to predict correctness at `t+1`, a label present in the next interaction. The target event is never passed to the feature builder. This objective evaluates a representation and does not select or predict a tutoring action.

## Graph, features, and GAT

`kg/neo4j_loader.py` retrieves actual KG links from Neo4j. `kg/kg_validator.py` checks interaction IDs, mappings, prerequisite references, chronological order, and split overlap. Unit tests use a small fixture built from actual supplied KG IDs and links, so they do not need database credentials.

`graph/local_subgraph.py` selects nodes by configurable undirected neighborhood hops around the current concept: associated skill, prerequisite/neighbor concepts, and linked problems enter the local node set. The selected subgraph retains each original relationship direction. `graph/pyg_data.py` encodes those directed links in `edge_index` and adds self-loops for attention.

`graph/node_features.py` separates structural values from learner values. The 16 float32 dimensions are: four node-type flags; log incident degree; current-concept flag; mastery; observed flag; recent accuracy; capped attempt count; scaled recent response time; clipped learning trend; recency; current-problem difficulty; current-problem flag; and current attempt number. Unseen concept learner statistics are zero with observed flag zero. Static KG structure is shared, while learner features use only that learner's prefix.

`models/gat.py` implements multi-head GAT attention in standard PyTorch because PyTorch Geometric is not installed in the supplied environment. Layer count, hidden/output dimensions, heads, dropout, and pooling are configurable. `models/pooling.py` provides current-node, local-mean, and attention pooling. The default returns the current concept embedding with dimension 128.

## Run

Install the dependencies, add your Aura credentials to `.env`, then run the pipeline. The JSONL input copies are already placed in `data/raw/`. To refresh them from the supplied Downloads paths:

```cmd
python -m pip install -r requirements.txt
python scripts/import_inputs.py
```

With credentials filled, continue with:

```cmd
python scripts/validate_data.py
python scripts/build_states.py
python scripts/train.py
python scripts/embed_states.py --split test
python -m unittest discover -s tests -v
```

Training caps and other settings are in `configs/config.yaml`. Training saves `artifacts/gat_checkpoint.pt`, `artifacts/config.json`, `artifacts/metrics.json`, and one inspected embedding row in `artifacts/state_embeddings.jsonl`. `scripts/embed_states.py` can export embeddings for all states or one supplied split. Evaluation reports next-correctness loss, accuracy, and AUC when both classes are present. The embedding files include state metadata and a fixed-size vector, with no action, reward, Qwen response, PPO, or GRPO data.

## Modules

- `adaptive_tutor/kg/`: live Neo4j loading, local graph representation, and validation.
- `adaptive_tutor/learner/`: interaction schema loading, chronological grouping, leakage-safe prefix states, and per-concept feature statistics.
- `adaptive_tutor/graph/`: configurable local subgraphs, numerical features, and directed tensor construction.
- `adaptive_tutor/models/`: GAT encoder and state pooling.
- `adaptive_tutor/training/`: next-event correctness objective, training, and evaluation.
- `scripts/`: import supplied files, validate source data, materialize states, and run training/evaluation.
- `tests/`: offline KG fixture, temporal state/leakage, and GAT checks.

## Data flow and dimensions

For a state `S_t`, construct the history prefix `[e_1,...,e_t]`; select an `h`-hop local graph with `N` nodes and `E` directed links; build `x ∈ R^(N×16)` and `edge_index ∈ Z^(2×(E+N))` (the extra `N` edges are self-loops); the GAT produces `H ∈ R^(N×128)`; current-node pooling returns `z_t ∈ R^128`. A run writes a real test learner example and prints the observed node/edge counts and tensor dimensions.

The GAT learns a useful embedding only to the extent supported by the next-correctness proxy task. It is not trained as a tutoring policy, and later policy learning should consume the saved embedding separately.
