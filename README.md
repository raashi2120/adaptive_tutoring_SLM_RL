# Adaptive tutoring state representation

This repository implements KG + learner history → temporal learner state → local graph → GAT pretraining, followed by graph-conditioned Qwen PPO or GRPO training in a configurable stochastic learner simulator. GAT pretraining remains unchanged. Both policy trainers load and freeze that encoder, initialize a linear graph-to-Qwen projection, and update the projection and Qwen LoRA adapters using simulator rewards plus optional scores from a frozen Gemini or Ollama judge.

> Projection has no separate pretraining stage, dataset, or action-label objective. PPO action log probabilities and reward-derived advantages provide its learning signal. GRPO compares candidate actions within each state and follows one sampled candidate through a sequential episode.

## Supplied data and KG

`data/raw/` contains the supplied interaction JSONL and the train/validation/test learner-state JSONL files. The state files provide the reference schema and learner-level split. Their `prompt` field is intentionally dropped because it asks for tutoring intervention text; it is not a state feature or label. Any leftover copy of the previous Neo4j command-history text is unused and not required to run the pipeline.

The KG is loaded live from Neo4j Aura by `kg/neo4j_loader.py`. It reads Domain, Skill, Concept, and Problem nodes plus the explicit `CONTAINS`, `HAS_PROBLEM`, and `PREREQUISITE_OF` edges. It expects entity IDs in `id` (falling back to `name`) and the relationship directions shown in the existing graph. The `.env` file is ignored by Git; `.env.example` documents the keys. Fill the Neo4j values if loading from Aura. Gemini needs `GEMINI_API_KEY`; Ollama needs its local service running and the configured model downloaded. Credentials are never included in source or printed by the pipeline.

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
- `adaptive_tutor/models/`: GAT encoder, graph-to-Qwen projection, Qwen loader, and autoregressive policy.
- `adaptive_tutor/env/`: stochastic simulated learner with configurable quiz, action effects, and mastery updates.
- `adaptive_tutor/training/`: GAT next-event objective plus PPO rollout objectives and optimizer.
- `scripts/`: import supplied files, validate and materialize states, pretrain GAT, and train the PPO tutor.
- `tests/`: offline KG fixture, temporal leakage, simulator behavior, and PPO gradient/freeze checks.

## Data flow and dimensions

For a state `S_t`, construct the history prefix `[e_1,...,e_t]`; select an `h`-hop local graph with `N` nodes and `E` directed links; build `x ∈ R^(N×16)` and `edge_index ∈ Z^(2×(E+N))` (the extra `N` edges are self-loops); the GAT produces `H ∈ R^(N×128)`; current-node pooling returns `z_t ∈ R^128`. A run writes a real test learner example and prints the observed node/edge counts and tensor dimensions.

`adaptive_tutor.models.policy.GraphQwenPolicy` conditions Qwen on the frozen GAT representation through the trainable projection token, plus a text prompt containing the current learner context. Qwen's language-model probabilities select one of five allowed strategies (Quiz, Practice, Hint, Feedback, Example), then Qwen generates the tutoring response. PPO scores the selected action and generated response tokens together. A reference distribution comes from the same frozen Qwen base weights with its LoRA adapter disabled; a configurable KL penalty keeps the tuned policy near that reference. There are no optimal-action labels and no projection pretraining phase. `adaptive_tutor.env.LearnerSimulator` receives that action and response, samples a same-concept quiz outcome, and updates mastery. Its reward is `mastery_after - mastery_before`. The configured `incorrect_gain: - 0.25` makes mastery decrease after an incorrect answer, so that mastery change also produces a negative reward. When enabled, the frozen LLM judge separately scores action fit, factual accuracy, concept relevance, learner-level fit, and pedagogical usefulness. Its small centered score bonus and critical-error penalty are added to the simulator reward for PPO/GRPO updates. The judge is not trained; only Qwen LoRA and the projection are updated, while GAT remains frozen.

### LLM judge

The judge is enabled by default in `configs/config.yaml`. PPO and GRPO use the same provider-independent judge interface. The judge receives a minimal learner context without learner or problem IDs, plus the sampled action and response. It returns structured JSON scores; the simulator outcome is not included in the judge prompt. By default, the provider is Gemini 3.8 Flash. To use a local Ollama model instead, change only these config values:

```yaml
llm_judge:
  provider: ollama
  model: qwen2.5:3b  # replace with any JSON-capable model downloaded in Ollama
```

Keep the other `llm_judge` settings as they are. Make sure Ollama is running and that the named model is available locally. To switch back, set `provider: gemini` and provide `GEMINI_API_KEY` in `.env`. No PPO/GRPO code edits are needed when switching providers. Ollama judging runs on your machine; Gemini sends the minimal context and generated response to Google's API.

PPO makes one judge request per rollout turn. GRPO judges every candidate, so with the default four-candidate group it makes four requests per turn. Judge scores, simulator rewards, and combined training rewards are logged separately. Episode `total_reward` remains the simulator-only mastery reward; `total_training_reward` includes the judge shaping term. Set `llm_judge.enabled: false` to run simulator-only training. For fair algorithm comparisons, use the same judge provider/model, rubric, and weights for PPO and GRPO.

## PPO simulator training

First run GAT pretraining as described above so `artifacts/gat_checkpoint.pt` exists. Then run:

```powershell
python scripts/train_ppo.py
```

The PPO script starts episodes from prefixes of the training-split learner histories, freezes the pretrained GAT, loads Qwen with LoRA, and runs simulated multi-turn tutoring. The simulator's action effects, logistic response parameters, quiz difficulty, mastery update (`alpha: 0.2`), and seed are in `configs/config.yaml`. It logs mastery before/after, action, quiz difficulty, probability of correctness, outcome, simulator reward, judge scores, and combined training reward. The resulting adapter, projector/value checkpoint, and episode metrics are written to `artifacts/ppo/`.

## GRPO simulator training

After GAT pretraining, run:

```powershell
python scripts/train_grpo.py
```

To train GRPO and then evaluate the resulting policy in one command, run:

```powershell
python scripts/run_grpo_and_evaluate.py
```

If the configured GRPO output directory already contains files, the runner stops rather than replacing them. Back up the existing run or pass `--overwrite` to intentionally start over in that directory.

GRPO inherits the episode count and five-turn episode length from the PPO settings unless overridden in a `grpo` section in `configs/config.yaml`. At each turn it samples a group of four candidate tutoring actions, scores each candidate with the simulator and (when enabled) the configured LLM judge, then uses within-group combined-reward advantages for training. One sampled candidate is committed to the episode simulator, which continues through the remaining turns. Metrics include simulator-only `total_reward`, combined `total_training_reward`, judge scores, and per-turn candidate groups. Learner starts are selected deterministically from the configured seed in both PPO and GRPO so reruns with matching settings use the same learner/history prefixes. Results are written to `artifacts/grpo/`.

For a head-to-head comparison, rerun both trainers with the same shared simulator and episode settings. Each episode then contains the same number of sequential learner turns and reports the same episode-level outcomes; GRPO's candidate rewards remain internal training signals and should not be compared directly to PPO episode rewards.

To plot the saved episode rewards and action counts with Matplotlib, run:

```powershell
python scripts/visualization_ppo_results.py
```

This writes `artifacts/ppo/ppo_results.png`. Use `--input` or `--output` to select different files.

This environment is a controllable development simulator, not a validated model of human learning. Simulation reward improvements should not be interpreted as evidence of real-world tutoring effectiveness.

The configured base model is `Qwen/Qwen2.5-1.5B`. Install dependencies and load it for a text-generation smoke run with:

```powershell
python -m pip install -r requirements.txt
python scripts/chat_qwen.py "Explain fractions to a middle-school learner."
```

The first run downloads the weights from Hugging Face and caches them locally. You can change the `qwen.model_name` value in `configs/config.yaml`. Loading/generating with Qwen does not require Neo4j; the GAT state pipeline still does.
