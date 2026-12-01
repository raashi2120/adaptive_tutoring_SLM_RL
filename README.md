
# Adaptive Tutoring: State Representation Using Knowledge Graphs and Reinforcement Learning

This repository implements a Knowledge Graph and Reinforcement Learning-based adaptive tutoring framework. It combines learner interaction histories, temporal state construction, graph representation learning, and language model-based tutoring to develop adaptive tutoring policies.

The framework follows a two-stage training approach:

1. **Learner State Representation Learning:** Learner interaction histories are combined with a Knowledge Graph (KG) to construct temporal learner states and corresponding local graph representations. A Graph Attention Network (GAT) is pretrained using a next-interaction prediction objective to learn meaningful representations of learner knowledge and learning progress.
2. **Reinforcement Learning-Based Tutoring:** The pretrained GAT encoder is integrated with a Qwen language model through a trainable graph-to-Qwen projection. Proximal Policy Optimization (PPO) and Group Relative Policy Optimization (GRPO) optimize tutoring policies through interactions with a configurable stochastic learner simulator.

During policy training, the GAT encoder remains frozen, while the graph-to-Qwen projection and Qwen LoRA adapters are jointly optimized using simulator rewards and optional feedback from a frozen LLM judge.

The learner is simulated. Therefore, improvements observed during training reflect performance under the configured simulation environment and should not be interpreted as evidence of improved learning outcomes in real students.

---

## 1. System Architecture

The overall pipeline consists of the following stages:

```text
                 Neo4j Knowledge Graph
                          |
             Learner Interaction History
                          |
                          v
               Temporal State Construction
                          |
                          v
                 Local Subgraph Selection
                          |
                          v
                  Node Feature Construction
                          |
                          v
                Graph Attention Network
                         (GAT)
                          |
                          v
                Learner State Embedding
                       (128-D)
                          |
                          v
                Graph-to-Qwen Projection
                      (Trainable)
                          |
                          v
                  Qwen Language Model
                       (LoRA)
                          |
                          v
               Tutoring Strategy Selection
                          |
                   +------+------+
                   |             |
                   v             v
                  PPO           GRPO
                   |             |
                   +------+------+
                          |
                          v
                 Learner Simulator
                          |
                          v
                    Mastery Update
                          |
                          v
                        Reward
                          |
                          v
                 Policy Optimization

                  Optional LLM Judge
                          |
                          v
                 Additional Reward
                      Feedback
```

### Training Components

| Stage | Component | Purpose |
|---|---|---|
| 1 | Temporal State Construction | Build learner states from chronological interaction histories |
| 2 | Knowledge Graph Processing | Retrieve and validate learner-related graph entities and relationships |
| 3 | Local Subgraph Construction | Extract the relevant neighborhood around the current learning concept |
| 4 | GAT Pretraining | Learn graph-based learner-state representations |
| 5 | Graph-to-Qwen Integration | Project graph embeddings into the language model's representation space |
| 6 | Policy Training | Optimize tutoring strategies using PPO or GRPO |
| 7 | Learner Simulation | Simulate learner responses and update concept mastery |
| 8 | LLM-based Evaluation | Evaluate the quality and relevance of generated tutoring interventions |

---

## 2. Data and Knowledge Graph

### 2.1 Learner Interaction Data

The framework uses learner interaction histories stored in JSONL format.

Each interaction contains information such as:

- Learner ID
- Interaction ID and chronological order
- Problem ID
- Associated concept and skill IDs
- Problem difficulty
- Question type
- Answer correctness
- Response time
- Attempt number
- Previous mastery
- Updated mastery

The repository contains the supplied interaction JSONL file and train, validation, and test learner-state JSONL files under `data/raw/`.

The learner-state files provide the reference schema and learner-level data splits. However, their preinitialized mastery values are not directly reused during state construction. Instead, state values are recomputed from the chronological interaction history so that only information available at that point in time is used.

The `prompt` field in the supplied state files is intentionally dropped because it requests tutoring intervention text rather than representing a learner-state feature or prediction label.

No tutoring action field is added to the original interaction schema.

### 2.2 Knowledge Graph

The Knowledge Graph is stored in **Neo4j Aura** and is loaded dynamically through:

`adaptive_tutor/kg/neo4j_loader.py`

The graph consists of four entity types:

- **Domain:** Represents the broader subject or learning domain.
- **Skill:** Represents a broader skill associated with multiple concepts.
- **Concept:** Represents an individual learning concept.
- **Problem:** Represents an assessment or learning problem associated with a concept.

The following relationships define the graph structure:

| Relationship | Description |
|---|---|
| `CONTAINS` | Represents hierarchical relationships between domains, skills, and concepts |
| `HAS_PROBLEM` | Connects concepts or relevant graph entities to problems |
| `PREREQUISITE_OF` | Represents prerequisite dependencies between concepts |

Entity identifiers are retrieved using the `id` property, falling back to `name` when necessary. The loader preserves the relationship directions defined in the existing Neo4j graph.

The knowledge graph provides the structural context required to understand relationships between concepts, skills, problems, and prerequisite dependencies.

### 2.3 Knowledge Graph Validation

The module `adaptive_tutor/kg/kg_validator.py` performs consistency checks before graph-based state construction.

It validates:

- Entity IDs referenced in interaction data.
- Entity mappings between learners, problems, concepts, and skills.
- Prerequisite references.
- Chronological ordering of learner interactions.
- Train, validation, and test split overlap.

Unit tests use a small graph fixture constructed from actual supplied KG IDs and relationships. This allows graph validation tests to run without Neo4j credentials.

---

## 3. Temporal Learner-State Construction

### 3.1 Temporal State Representation

The learner-state construction process converts a learner's interaction history into a sequence of temporal snapshots.

For a learner `u`, the state `S_t` is constructed **after interaction `t` and before the next tutoring decision**.

The state is derived exclusively from the observed interaction prefix:

```text
S_t = f(e_1, e_2, ..., e_t)
```

Here, `e_t` represents the learner's interaction at time `t`.

This chronological construction ensures that future information is not used while representing the learner's current knowledge state.

For example, when constructing `S_t`, the correctness of interaction `t+1` cannot be included as an input feature because that interaction has not yet occurred.

### 3.2 Historical Feature Extraction

The temporal state incorporates information derived from the learner's interaction history.

The following features are calculated:

- **Recent Accuracy:** Calculated using the learner's last five observed interactions.
- **Response Time:** Calculated from the last five observed events.
- **Concept Attempt Count:** Tracks the number of observed attempts for a particular concept.
- **Concept Mastery:** Uses the most recently observed mastery value for the concept.
- **Prerequisite Mastery:** Uses the last observed mastery value for each prerequisite concept.
- **Learning Trend:** Captures changes in the learner's observed performance.
- **Recency:** Represents how recently the learner interacted with a concept.

All learner-specific features are calculated using the chronological interaction prefix.

### 3.3 Handling Unobserved Prerequisite Mastery

A learner may not have interacted with every prerequisite concept.

When no interaction exists for a prerequisite, the framework assigns a configured default mastery value of `0.0` and marks the corresponding node feature as unobserved.

This distinction is important because the absence of an observed interaction does not necessarily indicate that the learner has no knowledge of the concept.

The default value is therefore used as a conservative representation when latent prerequisite mastery is unavailable from the interaction history.

The existing learner-state files may contain preinitialized mastery values that cannot be reconstructed from the supplied interaction stream. Newly constructed states consequently recompute mastery from the observed event prefix rather than relying on those values.

### 3.4 Next-Interaction Prediction Objective

The temporal state construction process is separate from the GAT's representation-learning objective.

The GAT uses the learner state after interaction `t` to predict the correctness of the next interaction:

```text
Learner State S_t  ----->  Predict Correctness at t+1
```

The correctness of interaction `t+1` acts as the target label.

The target interaction is never passed to the feature builder. This prevents information leakage while training the GAT.

The objective is to learn a meaningful representation of the learner's current knowledge state. It does not directly predict or select a tutoring action.

---

## 4. Local Graph Construction and Node Features

### 4.1 Local Subgraph Selection

Instead of processing the entire knowledge graph for every learner state, the framework extracts a smaller local neighborhood around the current concept.

This is implemented in:

`adaptive_tutor/graph/local_subgraph.py`

The local subgraph is selected using a configurable number of neighborhood hops.

Depending on the neighborhood size, the selected graph can contain:

- The current learning concept.
- Its associated skill.
- Prerequisite concepts.
- Neighboring concepts.
- Problems linked to the selected concepts.

The neighborhood selection is performed using undirected connectivity to identify relevant nodes.

However, the original relationship directions are preserved when constructing the graph tensors. This allows the GAT to operate on the actual directed knowledge graph relationships.

### 4.2 Graph Tensor Construction

The selected local graph is converted into tensors through:

`adaptive_tutor/graph/pyg_data.py`

Two primary graph inputs are constructed:

- `x`: Contains the numerical feature representation of each selected node.
- `edge_index`: Contains the connectivity information between graph nodes.

The original directed relationships are retained in `edge_index`.

Self-loops are also added so that each node can attend to its own feature representation during graph attention.

### 4.3 Node Feature Engineering

Each selected graph node is represented using a **16-dimensional float32 feature vector**.

The feature dimensions are:

| Feature | Description |
|---|---|
| Node Type Flags (4) | One-hot representation of Domain, Skill, Concept, and Problem |
| Log Incident Degree | Represents the connectivity of the node |
| Current Concept Flag | Indicates whether the node is the current learning concept |
| Mastery | Represents the learner's observed mastery |
| Observed Flag | Indicates whether mastery is based on an observed interaction |
| Recent Accuracy | Represents recent learner performance |
| Capped Attempt Count | Represents the number of attempts for the concept |
| Scaled Response Time | Represents recent response-time information |
| Learning Trend | Represents the observed learning trend |
| Recency | Represents how recently the learner interacted with the concept |
| Current Problem Difficulty | Represents the difficulty of the current problem |
| Current Problem Flag | Identifies the current problem node |
| Current Attempt Number | Represents the learner's attempt number |

The feature construction separates static graph properties from learner-specific information.

- Static structural properties are shared across learners.
- Learner-specific features are calculated from the learner's interaction history.
- Unobserved concept statistics are initialized to zero and marked using the observed flag.

This enables the GAT to learn from both graph structure and learner-specific information.

---

## 5. Graph Attention Network (GAT)

### 5.1 GAT Architecture

The Graph Attention Network learns representations by aggregating information from connected nodes in the local knowledge graph.

It is implemented in:

`adaptive_tutor/models/gat.py`

The implementation uses standard PyTorch rather than PyTorch Geometric, which is not installed in the supplied environment.

The GAT uses a multi-head attention mechanism to learn the relative importance of neighboring nodes during information aggregation.

For a node `i`, its updated representation is computed by aggregating transformed representations of its neighboring nodes:

```text
h_i' = σ( Σ [ α_ij × W × h_j ] )
        j ∈ N(i)
```

where:

- `h_i` represents the original node feature vector.
- `W` represents the learnable transformation matrix.
- `N(i)` represents the neighborhood of node `i`.
- `α_ij` represents the attention coefficient between nodes `i` and `j`.
- `σ` represents the activation function.

The attention coefficients allow the model to assign different importance weights to neighboring nodes instead of treating every connection equally.

### 5.2 Configurable Architecture

The following GAT parameters are configurable:

- Number of GAT layers.
- Hidden dimensions.
- Output dimensions.
- Number of attention heads.
- Dropout.
- Pooling method.

The default configuration produces a **128-dimensional node embedding**.

### 5.3 Graph Pooling

The framework supports three pooling approaches, implemented in:

`adaptive_tutor/models/pooling.py`

1. **Current-Node Pooling:** Uses the embedding of the current learning concept as the learner-state representation.
2. **Local-Mean Pooling:** Computes the mean representation of nodes in the local subgraph.
3. **Attention Pooling:** Uses attention-based aggregation to obtain a graph-level representation.

The default configuration uses current-node pooling, returning the 128-dimensional embedding of the current concept.

### 5.4 GAT Pretraining

The GAT is pretrained using the next-interaction prediction objective:

```text
S_t  ----->  Predicted Correctness at t+1
```

The actual correctness of the next interaction serves as the training label.

The objective is to learn graph representations that capture the learner's knowledge state and interaction context.

The pretrained GAT checkpoint is subsequently loaded by both PPO and GRPO trainers and remains frozen throughout policy optimization.

---

## 6. Graph-to-Qwen Integration

### 6.1 Graph-Conditioned Language Model

The pretrained GAT produces a 128-dimensional learner-state embedding.

This embedding is integrated with Qwen through a trainable linear graph-to-Qwen projection.

The projection maps the graph representation into the language model's embedding space, allowing the language model to condition its tutoring decisions on the learner's graph-based state.

The policy also receives a text prompt containing the current learner context.

The overall input to the tutoring policy therefore consists of:

1. The projected graph representation.
2. The textual learner context.

### 6.2 Policy Architecture

The policy is implemented through:

`adaptive_tutor/models/policy.py`

The configured base language model is:

`Qwen/Qwen2.5-1.5B`

The model uses LoRA adapters for parameter-efficient policy optimization.

The graph-to-Qwen projection and LoRA adapters are trainable, whereas the pretrained GAT encoder remains frozen.

### 6.3 Tutoring Strategy Selection

The Qwen model selects one of five predefined tutoring strategies:

| Action | Description |
|---|---|
| Quiz | Assess the learner's understanding of the current concept |
| Practice | Provide additional practice opportunities |
| Hint | Offer guidance to help the learner solve a problem |
| Feedback | Provide feedback based on learner performance |
| Example | Provide an illustrative example of the concept |

Qwen's language-model probabilities are used to select one of the allowed strategies.

After selecting a strategy, the model autoregressively generates the corresponding tutoring response.

The policy therefore learns both the selection of tutoring strategies and the generation of tutoring responses.

### 6.4 Projection Learning During Reinforcement Learning

The graph-to-Qwen projection does not undergo an independent pretraining stage.

Instead, it is optimized jointly with the Qwen LoRA adapters during PPO or GRPO training.

The reinforcement learning objectives provide the learning signal for the projection through policy log probabilities and reward-derived advantages.

There are no predefined optimal-action labels.

### 6.5 KL Regularization

During PPO training, the selected action and generated response tokens are evaluated using their policy log probabilities.

A reference distribution is obtained from the same frozen Qwen base model with its LoRA adapter disabled.

A configurable KL penalty is applied to discourage the updated policy from deviating excessively from the original Qwen model.

This helps preserve the pretrained language model's behavior while allowing the policy to adapt to the tutoring environment.

---

## 7. Learner Simulator and Reward Design

### 7.1 Simulated Learner Environment

The learner environment is implemented through:

`adaptive_tutor/env/`

The simulator receives the selected tutoring action and generated response, samples a same-concept quiz outcome, and updates the learner's mastery.

The simulation environment is stochastic and configurable, allowing different tutoring strategies to produce different learner outcomes.

The following parameters are configurable:

- Tutoring action effects.
- Logistic response parameters.
- Quiz difficulty.
- Mastery update parameters.
- Random seed.

### 7.2 Mastery Update

The simulator updates the learner's mastery after each tutoring interaction.

The configured mastery update parameter is:

```yaml
alpha: 0.2
```

The simulator also uses configurable action effects and response probabilities to determine the learner's response to a tutoring intervention.

For an incorrect answer, the configured parameter is:

```yaml
incorrect_gain: -0.25
```

This allows mastery to decrease following an incorrect answer.

### 7.3 Reward Calculation

The primary simulator reward is defined as the change in learner mastery:

```text
r_t = M_(t+1) - M_t
```

where:

- `M_t` is the learner's mastery before the tutoring interaction.
- `M_(t+1)` is the learner's mastery after the interaction.

A positive mastery change produces a positive reward, while a decrease in mastery produces a negative reward.

This provides a direct learning-progress signal for reinforcement learning-based policy optimization.

### 7.4 LLM-Based Reward Shaping

In addition to the simulator reward, the framework supports an optional frozen LLM judge.

The judge evaluates the quality of the generated tutoring intervention and provides additional feedback to the reinforcement learning policy.

The combined training reward incorporates:

- Simulator mastery reward.
- Centered judge score bonus.
- Critical-error penalty, when applicable.

The judge is not trained. Its scores are used only as an additional reward signal.

The GAT remains frozen, while the Qwen LoRA adapters and graph-to-Qwen projection are optimized.

---

## 8. LLM Judge

### 8.1 Overview

The LLM judge evaluates the quality and pedagogical suitability of the generated tutoring intervention.

It is enabled by default in `configs/config.yaml`.

Both PPO and GRPO use the same provider-independent judge interface.

The judge receives:

- Minimal learner context.
- Selected tutoring action.
- Generated tutoring response.

Learner and problem IDs are excluded from the judge input. The simulator outcome is also not included in the judge prompt.

The judge returns structured JSON scores based on five evaluation dimensions:

| Evaluation Dimension | Description |
|---|---|
| Action Fit | Whether the selected tutoring strategy is appropriate |
| Factual Accuracy | Whether the generated response is factually correct |
| Concept Relevance | Whether the response addresses the intended concept |
| Learner-Level Fit | Whether the response is appropriate for the learner's level |
| Pedagogical Usefulness | Whether the intervention is educationally useful |

The resulting scores are incorporated into the training reward through a configurable centered score bonus and critical-error penalty.

### 8.2 Supported Providers

The framework supports two LLM judge providers:

- **Gemini:** Uses the Gemini API.
- **Ollama:** Runs a locally hosted language model.

The default configuration uses Gemini 3.8 Flash.

To use Ollama instead, modify the following configuration in `configs/config.yaml`:

```yaml
llm_judge:
  provider: ollama
  model: qwen2.5:3b
```

The model can be replaced with any JSON-capable model downloaded in Ollama.

The remaining `llm_judge` configuration settings can be kept unchanged.

Ensure that the Ollama service is running and that the configured model is available locally.

To switch back to Gemini:

```yaml
llm_judge:
  provider: gemini
```

Add the corresponding API key to `.env`:

```env
GEMINI_API_KEY=your_api_key
```

Switching providers does not require modifications to the PPO or GRPO training code.

**Privacy and execution considerations:**

- Ollama executes locally on the machine.
- Gemini sends the minimal learner context and generated tutoring response to Google's API.
- Credentials are stored in `.env` and are not included in source code.

### 8.3 Judge Integration with PPO and GRPO

The judge is integrated differently depending on the reinforcement learning algorithm.

**PPO:**

PPO makes one judge request per rollout turn. The judge evaluates the selected tutoring action and generated response.

**GRPO:**

GRPO evaluates every candidate in the sampled action group. With the default group size of four, this results in four judge requests per turn.

Judge scores, simulator rewards, and combined training rewards are logged separately.

The episode metrics distinguish between:

- `total_reward`: Total simulator-only mastery reward.
- `total_training_reward`: Total reward including the judge shaping term.

To disable judge-based reward shaping and use simulator-only training:

```yaml
llm_judge:
  enabled: false
```

For a fair comparison between PPO and GRPO, the same judge provider, model, evaluation rubric, and reward weights should be used.

---

## 9. PPO-Based Tutoring Policy Training

### 9.1 Proximal Policy Optimization

PPO is used to optimize the Qwen-based tutoring policy through sequential interactions with the simulated learner.

The policy observes the learner's current state, selects a tutoring strategy, generates a response, and receives feedback from the simulator.

The collected experience is used to update the policy.

The PPO training process follows these steps:

1. Select a learner and construct the current temporal state.
2. Extract the corresponding local graph.
3. Obtain the learner-state embedding from the frozen GAT.
4. Project the graph embedding into the Qwen representation space.
5. Generate a tutoring strategy and response.
6. Pass the intervention to the learner simulator.
7. Observe the quiz outcome and mastery change.
8. Obtain optional LLM judge scores.
9. Calculate the combined training reward.
10. Use the collected rollout experience to update the Qwen LoRA adapters and graph-to-Qwen projection.

The policy uses a KL penalty to remain close to the original Qwen reference distribution.

### 9.2 PPO Configuration

The following settings are configurable through `configs/config.yaml`:

- Number of training episodes.
- Episode length.
- Learning rate and optimizer parameters.
- KL penalty.
- Simulator action effects.
- Logistic response parameters.
- Quiz difficulty.
- Mastery update parameter.
- Random seed.
- LLM judge settings.

PPO episodes begin from prefixes of learner histories belonging to the training split.

Learner starts are selected deterministically using the configured seed.

### 9.3 Running PPO Training

First, complete GAT pretraining so that `artifacts/gat_checkpoint.pt` exists.

Then execute:

```powershell
python scripts/train_ppo.py
```

The PPO trainer loads and freezes the pretrained GAT, initializes Qwen with LoRA, and performs simulated multi-turn tutoring.

The training process logs:

- Mastery before and after the interaction.
- Selected tutoring action.
- Quiz difficulty.
- Probability of correctness.
- Simulated quiz outcome.
- Simulator reward.
- LLM judge scores, when enabled.
- Combined training reward.

The resulting policy adapter, projector/value checkpoint, and episode metrics are saved under:

```text
artifacts/ppo/
```

---

## 10. GRPO-Based Tutoring Policy Training

### 10.1 Group Relative Policy Optimization

GRPO provides an alternative reinforcement learning approach for optimizing the tutoring policy.

Instead of relying on a separate value model or critic to estimate advantages, GRPO compares the rewards of multiple candidate actions within the same learner state.

At each tutoring turn, the policy samples a group of candidate tutoring interventions.

Each candidate is evaluated using the learner simulator and, when enabled, the LLM judge.

The resulting rewards are used to calculate within-group relative advantages.

One sampled candidate is then committed to the simulator, and the learner episode continues sequentially.

### 10.2 GRPO Training Process

The GRPO training process follows these steps:

1. Construct the learner's current temporal state.
2. Obtain the corresponding graph representation from the frozen GAT.
3. Condition Qwen using the projected graph embedding and learner context.
4. Sample a group of candidate tutoring strategies.
5. Generate candidate tutoring responses.
6. Evaluate each candidate using the simulator.
7. Obtain optional LLM judge scores for each candidate.
8. Calculate combined rewards and within-group advantages.
9. Update the Qwen LoRA adapters and graph-to-Qwen projection.
10. Commit one sampled candidate to the simulator and continue the episode.

The default GRPO group size is four.

### 10.3 GRPO Configuration

GRPO inherits the episode count and five-turn episode length from the PPO settings unless overridden in a separate `grpo` section in `configs/config.yaml`.

Its configurable parameters include:

- Candidate group size.
- Training episodes.
- Episode length.
- Optimization parameters.
- Simulator settings.
- LLM judge configuration.

Learner starts are selected deterministically from the configured seed in both PPO and GRPO. This allows runs with matching settings to use the same learner and interaction-history prefixes.

### 10.4 Running GRPO Training

After completing GAT pretraining, execute:

```powershell
python scripts/train_grpo.py
```

To run GRPO training followed by policy evaluation in a single command:

```powershell
python scripts/run_grpo_and_evaluate.py
```

The evaluation runner checks whether the configured GRPO output directory already contains files. If it does, the runner stops instead of replacing existing results.

To intentionally start a new run in that directory, use:

```powershell
python scripts/run_grpo_and_evaluate.py --overwrite
```

The GRPO training process records:

- Simulator-only episode rewards.
- Combined training rewards.
- LLM judge scores.
- Candidate action groups.
- Per-turn candidate rewards.
- Training metrics.

The resulting checkpoints and metrics are saved under:

```text
artifacts/grpo/
```

---

## 11. PPO and GRPO Comparison

The framework supports a direct comparison between PPO and GRPO under the same learner simulation environment.

Both algorithms share:

- The same pretrained GAT encoder.
- The same graph-to-Qwen architecture.
- The same base Qwen model.
- The same learner simulator.
- The same tutoring action space.
- The same mastery-based reward definition.
- The same optional LLM judge interface.

The primary difference lies in how the algorithms use sampled tutoring interventions to optimize the policy.

| Aspect | PPO | GRPO |
|---|---|---|
| Optimization Approach | Proximal Policy Optimization | Group Relative Policy Optimization |
| Action Sampling | Samples a tutoring strategy at each turn | Samples a group of candidate strategies |
| Reward Evaluation | Evaluates the selected intervention | Evaluates every candidate in the group |
| Advantage Estimation | Uses PPO rollout objectives and reward-derived advantages | Uses within-group relative reward advantages |
| Episode Execution | Sequential multi-turn episodes | Sequential multi-turn episodes with candidate-group evaluation |
| LLM Judge Calls | One per rollout turn | One per candidate |
| Group Size | Not applicable | Four by default |

For a fair head-to-head comparison, both algorithms should use:

- Identical simulator configurations.
- Matching episode counts and episode lengths.
- The same learner starting prefixes.
- The same random seed.
- The same LLM judge provider and model.
- The same judge rubric and reward weights.
- The same evaluation procedure.

The simulator-only episode reward is the appropriate common outcome metric.

GRPO candidate-group rewards are internal training signals and should not be compared directly with PPO episode rewards.

---

## 12. Evaluation and Visualization

The framework records training metrics separately for simulator rewards and judge-based reward shaping.

The PPO visualization script plots the saved episode rewards and action counts using Matplotlib.

Execute:

```powershell
python scripts/visualization_ppo_results.py
```

The generated visualization is saved to:

```text
artifacts/ppo/ppo_results.png
```

Alternative input and output files can be supplied using:

```powershell
python scripts/visualization_ppo_results.py --input <path> --output <path>
```

### GAT Evaluation

GAT evaluation reports:

- Next-interaction correctness loss.
- Prediction accuracy.
- AUC, when both classes are present.

The generated state embeddings contain state metadata and a fixed-size representation vector.

They do not contain tutoring actions, rewards, Qwen responses, or PPO/GRPO training data.

---

## 13. Setup and Execution

### 13.1 Requirements

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

### 13.2 Environment Configuration

Create a `.env` file using `.env.example` as a reference.

Add the Neo4j Aura connection credentials if the knowledge graph is being loaded from Neo4j Aura.

For Gemini-based judging, also provide:

```env
GEMINI_API_KEY=your_api_key
```

The `.env` file is ignored by Git. Credentials are never included in source code.

For Ollama-based judging, ensure the local Ollama service is running and the configured model is downloaded.

### 13.3 Import Supplied Data

The JSONL input files are already placed under `data/raw/`.

To refresh them from the supplied Downloads paths, execute:

```cmd
python scripts/import_inputs.py
```

### 13.4 Validate Data and Build States

Run the validation and state construction scripts:

```bash
python scripts/validate_data.py
python scripts/build_states.py
```

These scripts validate the supplied data and construct leakage-safe temporal learner states.

### 13.5 Train the GAT

Train the graph representation model:

```bash
python scripts/train.py
```

### 13.6 Export Learner-State Embeddings

To export embeddings for the test split:

```bash
python scripts/embed_states.py --split test
```

The embedding script also supports exporting all available states or another supplied split.

### 13.7 Run Unit Tests

Execute the test suite:

```bash
python -m unittest discover -s tests -v
```

### 13.8 Train Reinforcement Learning Policies

After completing GAT pretraining, run either PPO or GRPO:

```bash
python scripts/train_ppo.py
```

```bash
python scripts/train_grpo.py
```

To run GRPO training followed by evaluation:

```bash
python scripts/run_grpo_and_evaluate.py
```

---

## 14. Configuration and Models

The primary configuration file is:

`configs/config.yaml`

It contains settings for:

| Configuration | Description |
|---|---|
| Neo4j | Connection and knowledge graph settings |
| Learner | Temporal state and interaction-history settings |
| Graph | Local neighborhood and graph construction settings |
| Node Features | Feature scaling and learner-state representation |
| GAT | Architecture, attention heads, dimensions, dropout, and pooling |
| Qwen | Base language model and LoRA settings |
| PPO | Episode settings and policy optimization parameters |
| GRPO | Candidate group size and policy optimization settings |
| Simulator | Quiz difficulty, action effects, response parameters, and mastery updates |
| LLM Judge | Provider, model, evaluation rubric, and reward shaping settings |

### Base Language Model

The configured base model is:

`Qwen/Qwen2.5-1.5B`

To perform a basic text-generation smoke test, execute:

```powershell
python scripts/chat_qwen.py "Explain fractions to a middle-school learner."
```

The first run downloads the model weights from Hugging Face and caches them locally.

The model can be changed by updating `qwen.model_name` in `configs/config.yaml`.

Loading and generating responses with Qwen does not require Neo4j credentials. However, the GAT state pipeline requires the knowledge graph connection.

---

## 15. Data Flow and Tensor Dimensions

The main data flow for a learner state can be summarized as follows.

**1. Temporal interaction history**

The state is constructed from the ordered interaction prefix:

```text
[e_1, e_2, ..., e_t]
```

**2. Local graph**

An `h`-hop neighborhood is extracted around the current concept.

- `N` = Number of selected graph nodes.
- `E` = Number of directed relationships in the selected graph.

**3. Node feature matrix**

Each node has 16 features:

```text
x.shape = (N, 16)
```

**4. Graph connectivity**

The directed relationships are represented using `edge_index`. Self-loops are added for all `N` nodes:

```text
edge_index.shape = (2, E + N)
```

**5. GAT output**

The GAT generates a 128-dimensional representation for each node:

```text
H.shape = (N, 128)
```

**6. Learner-state embedding**

With current-node pooling, the embedding of the current concept is selected:

```text
z_t.shape = (128,)
```

The graph embedding is then passed through the trainable graph-to-Qwen projection and supplied to the language model alongside the textual learner context.

A training or embedding run also writes an inspected test learner example and prints the observed node and edge counts and tensor dimensions.

---

## 16. Project Structure

```text
├── adaptive_tutor/
│   ├── kg/
│   │   ├── neo4j_loader.py       # Neo4j knowledge graph loading
│   │   └── kg_validator.py       # Graph and interaction validation
│   │
│   ├── learner/
│   │                              # Interaction loading, chronological
│   │                              # grouping, temporal state construction,
│   │                              # and learner feature statistics
│   │
│   ├── graph/
│   │   ├── local_subgraph.py     # Local neighborhood selection
│   │   ├── node_features.py      # Node feature construction
│   │   └── pyg_data.py           # Graph tensor construction
│   │
│   ├── models/
│   │   ├── gat.py                # Graph Attention Network
│   │   ├── pooling.py            # Graph pooling methods
│   │   └── policy.py             # Graph-conditioned Qwen policy
│   │
│   ├── env/
│   │                              # Stochastic learner simulator,
│   │                              # quiz outcomes, and mastery updates
│   │
│   └── training/
│                                  # GAT pretraining, PPO/GRPO
│                                  # rollout objectives, and optimization
│
├── scripts/
│   ├── import_inputs.py          # Import supplied data
│   ├── validate_data.py          # Validate interaction and KG data
│   ├── build_states.py           # Construct temporal learner states
│   ├── train.py                  # GAT pretraining
│   ├── embed_states.py           # Export learner-state embeddings
│   ├── train_ppo.py              # PPO policy training
│   ├── train_grpo.py             # GRPO policy training
│   ├── run_grpo_and_evaluate.py  # GRPO training and evaluation
│   ├── visualization_ppo_results.py
│   └── chat_qwen.py              # Qwen generation smoke test
│
├── configs/
│   └── config.yaml               # Main project configuration
│
├── data/
│   └── raw/                      # Supplied interaction and state JSONL files
│
├── artifacts/
│   ├── gat_checkpoint.pt         # Pretrained GAT checkpoint
│   ├── config.json               # Saved configuration
│   ├── metrics.json              # GAT training metrics
│   ├── state_embeddings.jsonl   # Exported learner-state embeddings
│   ├── ppo/                      # PPO checkpoints and metrics
│   └── grpo/                     # GRPO checkpoints and metrics
│
├── tests/                        # Unit tests and validation checks
│
├── .env.example                  # Environment variable template
├── requirements.txt
└── README.md
```

---

## 17. Output Artifacts

The framework generates different artifacts during GAT pretraining, embedding export, and reinforcement learning.

### GAT Artifacts

| Artifact | Description |
|---|---|
| `artifacts/gat_checkpoint.pt` | Trained GAT model checkpoint |
| `artifacts/config.json` | Configuration used during training |
| `artifacts/metrics.json` | GAT training and evaluation metrics |
| `artifacts/state_embeddings.jsonl` | Exported learner-state embeddings |

The embedding export contains state metadata and the fixed-size graph representation. It does not contain action labels, rewards, Qwen responses, or PPO/GRPO training data.

### PPO Artifacts

The PPO trainer writes its outputs under:

```text
artifacts/ppo/
```

These include the trained LoRA adapter, projector/value checkpoint, and episode-level metrics.

### GRPO Artifacts

The GRPO trainer writes its outputs under:

```text
artifacts/grpo/
```

These include policy checkpoints, episode metrics, judge scores, and candidate-group training information.

---

## 18. Limitations

The current framework uses a configurable stochastic learner simulator rather than real student interactions.

Consequently:

- Simulated mastery changes depend on the configured action effects and response parameters.
- Reward improvements reflect the simulator's assumptions.
- LLM judge scores provide an additional evaluation signal but do not establish actual learning effectiveness.
- The framework has not been validated through a controlled study with human learners.

The results should therefore be interpreted as a comparison of PPO and GRPO under a controlled simulated tutoring environment, rather than as evidence of real-world educational improvement.
