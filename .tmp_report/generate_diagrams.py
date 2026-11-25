import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle, FancyArrowPatch
import numpy as np

# Set standard styles
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# Colors
NAVY = '#1E3A8A'
DARK_BLUE = '#1E40AF'
MED_BLUE = '#3B82F6'
LIGHT_BLUE = '#EFF6FF'
BORDER_BLUE = '#93C5FD'

GREEN = '#065F46'
LIGHT_GREEN = '#ECFDF5'
BORDER_GREEN = '#6EE7B7'

AMBER = '#92400E'
LIGHT_AMBER = '#FFFBEB'
BORDER_AMBER = '#FCD34D'

PURPLE = '#5B21B6'
LIGHT_PURPLE = '#F5F3FF'
BORDER_PURPLE = '#C4B5FD'

SLATE = '#1E293B'
LIGHT_GRAY = '#F8FAFC'
BORDER_GRAY = '#CBD5E1'
TEXT_DARK = '#0F172A'
TEXT_MUTED = '#475569'

def draw_box(ax, xy, w, h, title, subtitle_lines, bg_color, border_color, title_color=TEXT_DARK, title_size=11, sub_size=8.5, radius=0.02):
    x, y = xy
    box = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={radius}",
                         facecolor=bg_color, edgecolor=border_color, linewidth=1.5, zorder=2)
    ax.add_patch(box)
    
    # Text positioning
    if subtitle_lines:
        t_y = y + h - 0.035
        ax.text(x + w/2, t_y, title, ha='center', va='top', fontsize=title_size, fontweight='bold', color=title_color, zorder=3)
        line_spacing = (h - 0.07) / (len(subtitle_lines) + 0.5)
        cur_y = t_y - 0.035
        for line in subtitle_lines:
            ax.text(x + w/2, cur_y, line, ha='center', va='top', fontsize=sub_size, color=TEXT_MUTED, zorder=3)
            cur_y -= line_spacing
    else:
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=title_size, fontweight='bold', color=title_color, zorder=3)

def draw_arrow(ax, start, end, label='', color='#334155', width=1.5, rad=0.0):
    arrow = FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={rad}",
                            arrowstyle='-|>', mutation_scale=14,
                            linewidth=width, color=color, zorder=4)
    ax.add_patch(arrow)
    if label:
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2 + 0.02
        ax.text(mid_x, mid_y, label, ha='center', va='bottom', fontsize=8, fontweight='bold', color=color, zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))

# ==========================================
# DIAGRAM 1: End-to-End System Architecture
# ==========================================
def create_diagram_1():
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Overall Container Layers
    # Title
    ax.text(0.5, 0.965, "System Architecture of the Adaptive Tutoring Framework", 
            ha='center', va='center', fontsize=14, fontweight='bold', color=NAVY)
    
    # Layer 1: Learner / Interaction Layer (Top)
    layer1 = FancyBboxPatch((0.04, 0.77), 0.92, 0.16, boxstyle="round,pad=0.01",
                            facecolor='#F8FAFC', edgecolor='#94A3B8', linewidth=1, linestyle='--', zorder=1)
    ax.add_patch(layer1)
    ax.text(0.06, 0.91, "LEARNER INTERACTION & INTERFACE LAYER", fontsize=9, fontweight='bold', color=NAVY)

    draw_box(ax, (0.06, 0.79), 0.26, 0.10, "Chronological Interaction Stream", 
             ["Historical logs: [e_1, ..., e_t]", "Correctness, RT, Attempt counts"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)
    draw_box(ax, (0.37, 0.79), 0.26, 0.10, "Target Interaction Context", 
             ["Current Concept & Problem ID", "Real-time query & student state"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)
    draw_box(ax, (0.68, 0.79), 0.26, 0.10, "Interactive Dialogue Manager", 
             ["Multi-turn conversational context", "Tutoring dialogue tracking"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)

    # Layer 2: Core Processing & Graph Representation Layer (Middle)
    layer2 = FancyBboxPatch((0.04, 0.40), 0.65, 0.34, boxstyle="round,pad=0.01",
                            facecolor='#F0FDF4', edgecolor='#86EFAC', linewidth=1, linestyle='--', zorder=1)
    ax.add_patch(layer2)
    ax.text(0.06, 0.72, "BACKEND CORE: TEMPORAL GRAPH NEURAL ENGINE", fontsize=9, fontweight='bold', color=GREEN)

    draw_box(ax, (0.06, 0.57), 0.28, 0.12, "Temporal State Builder", 
             ["Chronological prefix filter (<= t)", "16-D node feature extraction", "Strict future leakage prevention"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)
    
    draw_box(ax, (0.38, 0.57), 0.28, 0.12, "Curricular Subgraph Extractor", 
             ["1-hop concept neighborhood", "Preserved directed relations", "PyG Data representation"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)

    draw_box(ax, (0.22, 0.42), 0.30, 0.11, "Graph Attention Network (GAT)", 
             ["2-layer GAT, 4 attention heads", "Pretrained on next-correctness", "Output z_t in R^128 (Frozen during RL)"], LIGHT_AMBER, BORDER_AMBER, title_color=AMBER)

    # External Data: Knowledge Graph (Right side)
    layer_kg = FancyBboxPatch((0.72, 0.40), 0.24, 0.34, boxstyle="round,pad=0.01",
                              facecolor='#FAF5FF', edgecolor='#D8B4FE', linewidth=1, linestyle='--', zorder=1)
    ax.add_patch(layer_kg)
    ax.text(0.74, 0.72, "EXTERNAL CURRICULUM DATA", fontsize=9, fontweight='bold', color=PURPLE)

    draw_box(ax, (0.74, 0.57), 0.20, 0.12, "Neo4j Knowledge Graph", 
             ["Domain, Skill, Concept, Problem", "CONTAINS, PREREQUISITE_OF", "HAS_PROBLEM relations"], LIGHT_PURPLE, BORDER_PURPLE, title_color=PURPLE)
    
    draw_box(ax, (0.74, 0.42), 0.20, 0.11, "Curriculum Metadata", 
             ["Precomputed offline snapshot", "Problem difficulty ratings", "Validated schema links"], LIGHT_PURPLE, BORDER_PURPLE, title_color=PURPLE)

    # Layer 3: Policy, Simulation & Reward Layer (Bottom)
    layer3 = FancyBboxPatch((0.04, 0.04), 0.92, 0.33, boxstyle="round,pad=0.01",
                            facecolor='#FFFBEB', edgecolor='#FDE68A', linewidth=1, linestyle='--', zorder=1)
    ax.add_patch(layer3)
    ax.text(0.06, 0.35, "SLM POLICY GENERATION & REINFORCEMENT LEARNING FEEDBACK", fontsize=9, fontweight='bold', color=AMBER)

    draw_box(ax, (0.06, 0.20), 0.28, 0.12, "Graph-Conditioned SLM Policy", 
             ["Trainable Linear Projection: R^128 -> R^d_Q", "Qwen2.5-1.5B-Instruct backbone", "LoRA trainable adapters"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)

    draw_box(ax, (0.38, 0.20), 0.26, 0.12, "Tutoring Action & Generation", 
             ["Action: Quiz / Practice / Hint / Feedback / Example", "Pedagogical response token synthesis"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)

    draw_box(ax, (0.68, 0.20), 0.26, 0.12, "Simulated Learner Environment", 
             ["Stochastic logistic quiz outcome", "Dynamic mastery update (alpha=0.2)", "Base reward r_sim = delta m_t"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)

    draw_box(ax, (0.52, 0.06), 0.42, 0.11, "LLM-as-a-Judge Reward Shaping", 
             ["Frozen Gemini / Ollama rubric evaluator", "Action fit, pedagogical usefulness, relevance", "Total reward r_t = r_sim + r_judge"], LIGHT_PURPLE, BORDER_PURPLE, title_color=PURPLE)

    draw_box(ax, (0.06, 0.06), 0.42, 0.11, "Policy Optimizers (PPO / GRPO)", 
             ["PPO: GAE + Value Critic + Clipped Loss", "GRPO: Group Relative advantage (G=4)", "KL Divergence regularization to frozen base"], LIGHT_AMBER, BORDER_AMBER, title_color=AMBER)

    # Connecting Arrows
    draw_arrow(ax, (0.19, 0.79), (0.19, 0.69), "prefix logs")
    draw_arrow(ax, (0.50, 0.79), (0.50, 0.69), "target concept")
    draw_arrow(ax, (0.74, 0.63), (0.66, 0.63), "subgraph query")
    draw_arrow(ax, (0.34, 0.63), (0.38, 0.63), "state")
    draw_arrow(ax, (0.52, 0.57), (0.42, 0.53), "PyG graph")
    draw_arrow(ax, (0.20, 0.57), (0.32, 0.53), "16-D feats")
    
    # GAT to SLM
    draw_arrow(ax, (0.26, 0.42), (0.18, 0.32), "z_t (128-D)")
    # Policy to action
    draw_arrow(ax, (0.34, 0.26), (0.38, 0.26), "token logits")
    # Action to Simulator
    draw_arrow(ax, (0.64, 0.26), (0.68, 0.26), "action a_t")
    # Action to Judge
    draw_arrow(ax, (0.51, 0.20), (0.60, 0.17), "a_t, response")
    # Simulator to Judge / Reward
    draw_arrow(ax, (0.81, 0.20), (0.81, 0.17), "m_t update")
    # Reward to Optimizer
    draw_arrow(ax, (0.52, 0.11), (0.48, 0.11), "total r_t")
    # Optimizer updates Policy
    draw_arrow(ax, (0.20, 0.17), (0.20, 0.20), "policy grad", rad=0.2)

    plt.tight_layout()
    plt.savefig('.tmp_report/fig1_system_architecture.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print("Fig 1 created successfully!")

# ==========================================
# DIAGRAM 2: Four-Phase Processing Pipeline
# ==========================================
def create_diagram_2():
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.965, "Four-Phase End-to-End Processing Pipeline for Adaptive Tutoring", 
            ha='center', va='center', fontsize=13, fontweight='bold', color=NAVY)

    # 4 Sequential Blocks (Vertical)
    phases = [
        ("Phase 1: Knowledge Graph Ingestion & Modeling",
         ["Load curriculum entities: Domain, Skill, Concept, Problem",
          "Ingest relational schema: CONTAINS, PREREQUISITE_OF, HAS_PROBLEM",
          "Validate chronological interaction alignment and split partition integrity"],
         LIGHT_BLUE, BORDER_BLUE, NAVY, "Curricular Knowledge Graph (Neo4j / Snapshot)"),
         
        ("Phase 2: Temporal State Construction & Feature Engineering",
         ["Enforce strict temporal cutoff at decision boundary t (no future leakage)",
          "Compute rolling accuracy (k=5) and response time scaling (120s)",
          "Extract 1-hop concept neighborhood and assemble 16-D feature vectors"],
         LIGHT_GREEN, BORDER_GREEN, GREEN, "Local Graph Tensor (X in R^(Nx16), E in Z^(2x(M+N)))"),
         
        ("Phase 3: Graph Attention Network (GAT) Pretraining",
         ["Train 2-layer GAT with 4 attention heads on self-loops & directed edges",
          "Self-supervised representation learning: predict correctness at t+1",
          "Pool active concept representation into fixed 128-D vector z_t; freeze weights"],
         LIGHT_AMBER, BORDER_AMBER, AMBER, "Frozen GAT Checkpoint (gat_checkpoint.pt, z_t in R^128)"),
         
        ("Phase 4: Policy Optimization & Adaptive Tutoring",
         ["Trainable linear projection maps z_t -> continuous graph token in R^d_Q",
          "Qwen2.5-1.5B-Instruct evaluates 5 tutoring strategies (LoRA adapted)",
          "Dual optimization pathways: PPO (GAE value head) vs. GRPO (group relative)"],
         LIGHT_PURPLE, BORDER_PURPLE, PURPLE, "Optimized Tutoring Policy & LoRA Checkpoints")
    ]

    y_start = 0.76
    h_box = 0.13
    y_step = 0.22

    for i, (title, points, bg, border, t_color, artifact) in enumerate(phases):
        y = y_start - i * y_step
        # Main phase box
        draw_box(ax, (0.05, y), 0.62, h_box, title, points, bg, border, title_color=t_color, title_size=10.5, sub_size=8.5)
        # Side output artifact box
        draw_box(ax, (0.72, y + 0.02), 0.23, h_box - 0.04, "Produced Artifact", [artifact], '#F8FAFC', '#94A3B8', title_color=SLATE, title_size=9, sub_size=8)
        # Side connection arrow
        draw_arrow(ax, (0.67, y + h_box/2), (0.72, y + h_box/2), width=1.2)
        
        # Downward pipeline arrow
        if i < 3:
            draw_arrow(ax, (0.36, y), (0.36, y - y_step + h_box), width=2.0, color=NAVY)

    plt.tight_layout()
    plt.savefig('.tmp_report/fig2_four_phase_pipeline.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print("Fig 2 created successfully!")

# ==========================================
# DIAGRAM 3: Knowledge Graph Schema
# ==========================================
def create_diagram_3():
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.95, "Curricular Knowledge Graph Schema & Semantic Entity Relations", 
            ha='center', va='center', fontsize=13, fontweight='bold', color=NAVY)

    # Nodes
    # Domain
    draw_box(ax, (0.08, 0.70), 0.22, 0.14, "Domain Entity", 
             ["Type: Subject Domain", "e.g., Computer Science", "Properties: id, name"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)
    
    # Skill
    draw_box(ax, (0.42, 0.70), 0.22, 0.14, "Skill Entity", 
             ["Type: Competency Area", "e.g., Control Structures", "Properties: id, name, domain_id"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)

    # Concept A
    draw_box(ax, (0.25, 0.35), 0.24, 0.15, "Concept Node (Prerequisite)", 
             ["Type: Core Concept", "e.g., Conditional Logic", "16-D Feature Vector", "Mastery: m_prereq"], LIGHT_AMBER, BORDER_AMBER, title_color=AMBER)

    # Concept B (Target)
    draw_box(ax, (0.65, 0.35), 0.24, 0.15, "Concept Node (Target)", 
             ["Type: Active Target Concept", "e.g., While Loops", "16-D Feature Vector", "Current Mastery: m_t"], '#FEF2F2', '#FCA5A5', title_color='#991B1B')

    # Problem
    draw_box(ax, (0.65, 0.06), 0.24, 0.15, "Problem Entity", 
             ["Type: Coding Problem / Quiz", "Properties: id, difficulty (0-5)", "Question Type, Format"], LIGHT_PURPLE, BORDER_PURPLE, title_color=PURPLE)

    # Relationships / Edges
    draw_arrow(ax, (0.30, 0.77), (0.42, 0.77), "CONTAINS", width=2.0)
    draw_arrow(ax, (0.53, 0.70), (0.37, 0.50), "CONTAINS", width=2.0)
    draw_arrow(ax, (0.55, 0.70), (0.75, 0.50), "CONTAINS", width=2.0)
    draw_arrow(ax, (0.49, 0.42), (0.65, 0.42), "PREREQUISITE_OF", width=2.2, color='#B91C1C')
    draw_arrow(ax, (0.77, 0.35), (0.77, 0.21), "HAS_PROBLEM", width=2.0)

    # Neighborhood box indicator
    box_sub = FancyBboxPatch((0.22, 0.28), 0.70, 0.30, boxstyle="round,pad=0.02",
                             facecolor='none', edgecolor='#F59E0B', linewidth=1.5, linestyle=':', zorder=1)
    ax.add_patch(box_sub)
    ax.text(0.24, 0.56, "1-Hop Concept Centered Subgraph", fontsize=8.5, fontweight='bold', color=AMBER)

    plt.tight_layout()
    plt.savefig('.tmp_report/fig3_kg_schema.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print("Fig 3 created successfully!")

# ==========================================
# DIAGRAM 4: Temporal State Pipeline
# ==========================================
def create_diagram_4():
    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.965, "Leakage-Safe Temporal State Construction & Feature Engineering Pipeline", 
            ha='center', va='center', fontsize=12.5, fontweight='bold', color=NAVY)

    # Step 1: Raw Log
    draw_box(ax, (0.05, 0.75), 0.26, 0.13, "1. Raw Interaction Log", 
             ["Learner events: (u, t, problem, concept)", "Correctness, response time, attempt", "Unordered streaming data"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)

    # Step 2: Chronological Sort & Cutoff
    draw_box(ax, (0.37, 0.75), 0.26, 0.13, "2. Chronological Sorting & Cutoff", 
             ["Ascending timestamp sort by learner u", "Strict decision boundary cutoff: <= t", "Mask all future records (>= t+1)"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)

    # Step 3: Prefix Partition
    draw_box(ax, (0.69, 0.75), 0.26, 0.13, "3. History Prefix Partition", 
             ["Observed prefix H_t = [e_1, ..., e_t]", "Separate target label y_(t+1)", "Zero future information leakage"], LIGHT_AMBER, BORDER_AMBER, title_color=AMBER)

    draw_arrow(ax, (0.31, 0.81), (0.37, 0.81), width=1.8)
    draw_arrow(ax, (0.63, 0.81), (0.69, 0.81), width=1.8)

    # Arrow from top row to bottom row
    draw_arrow(ax, (0.82, 0.75), (0.82, 0.60), "Extract prefix", width=2.0)

    # Lower level boxes: Feature Extraction
    draw_box(ax, (0.55, 0.38), 0.40, 0.22, "4. 16-Dimensional Feature Construction", 
             ["Structural: Node type (4-D), log degree, current flag",
              "Performance: Rolling accuracy (k=5), scaled RT (/120s)",
              "Mastery: Concept mastery, capped attempts, trend",
              "Prerequisite: Last observed mastery (default 0.0 + flag)",
              "Context: Problem difficulty, current attempt number"], LIGHT_PURPLE, BORDER_PURPLE, title_color=PURPLE, sub_size=8)

    draw_box(ax, (0.05, 0.38), 0.42, 0.22, "5. Graph Topology & Subgraph Extraction", 
             ["Select target concept c* and 1-hop neighbors",
              "Retain directed edges: CONTAINS, PREREQUISITE_OF",
              "Add self-loops on all N nodes for self-attention",
              "Assemble PyG data: X in R^(Nx16), EdgeIndex in Z^(2x(M+N))"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN, sub_size=8)

    draw_arrow(ax, (0.55, 0.49), (0.47, 0.49), "Assign features to nodes", width=1.8)

    # Output to models
    draw_box(ax, (0.18, 0.08), 0.64, 0.16, "6. Machine Learning Input Representations", 
             ["Pretraining: Subgraph + Features -> GAT -> Predict correctness y_(t+1) in {0,1}",
              "RL Training: Subgraph + Features -> Frozen GAT -> z_t in R^128 -> Linear Projector -> Qwen Token",
              "Target correctness y_(t+1) completely isolated from input state S_t"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY, sub_size=8.5)

    draw_arrow(ax, (0.26, 0.38), (0.26, 0.24), "Graph tensors", width=2.0)
    draw_arrow(ax, (0.75, 0.38), (0.75, 0.24), "Node features", width=2.0)

    plt.tight_layout()
    plt.savefig('.tmp_report/fig4_temporal_state_pipeline.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print("Fig 4 created successfully!")

# ==========================================
# DIAGRAM 5: PPO vs GRPO Architecture
# ==========================================
def create_diagram_5():
    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    ax.text(0.5, 0.965, "Comparative Policy Optimization Framework: PPO with GAE vs. GRPO Group Scoring", 
            ha='center', va='center', fontsize=13, fontweight='bold', color=NAVY)

    # Shared Policy Module (Top)
    layer_shared = FancyBboxPatch((0.08, 0.75), 0.84, 0.16, boxstyle="round,pad=0.01",
                                  facecolor='#F8FAFC', edgecolor='#94A3B8', linewidth=1, linestyle='--', zorder=1)
    ax.add_patch(layer_shared)
    ax.text(0.10, 0.88, "SHARED GRAPH-CONDITIONED POLICY BACKBONE", fontsize=9, fontweight='bold', color=NAVY)

    draw_box(ax, (0.10, 0.77), 0.24, 0.09, "Learner State S_t", 
             ["Prefix history + 1-hop subgraph"], LIGHT_BLUE, BORDER_BLUE, title_color=NAVY)
    draw_box(ax, (0.38, 0.77), 0.24, 0.09, "Frozen GAT + Projector", 
             ["z_t in R^128 -> W_p z_t in R^d_Q"], LIGHT_GREEN, BORDER_GREEN, title_color=GREEN)
    draw_box(ax, (0.66, 0.77), 0.24, 0.09, "Qwen2.5-1.5B (LoRA)", 
             ["Trainable adapters, frozen base"], LIGHT_AMBER, BORDER_AMBER, title_color=AMBER)

    draw_arrow(ax, (0.34, 0.815), (0.38, 0.815), width=1.5)
    draw_arrow(ax, (0.62, 0.815), (0.66, 0.815), width=1.5)

    # Lane 1: PPO (Left Column)
    layer_ppo = FancyBboxPatch((0.04, 0.06), 0.44, 0.63, boxstyle="round,pad=0.01",
                               facecolor='#EFF6FF', edgecolor='#93C5FD', linewidth=1.2, zorder=1)
    ax.add_patch(layer_ppo)
    ax.text(0.06, 0.66, "PATHWAY A: PROXIMAL POLICY OPTIMIZATION (PPO)", fontsize=9.5, fontweight='bold', color=NAVY)

    draw_box(ax, (0.06, 0.52), 0.40, 0.11, "1. Sequential Single-Rollout", 
             ["Sample single action a_t in {Quiz, Practice, ...}", "Generate pedagogical response tokens"], '#FFFFFF', BORDER_BLUE, title_color=NAVY)

    draw_box(ax, (0.06, 0.37), 0.40, 0.11, "2. Critic Value Head V_phi(S_t)", 
             ["Trainable state-value estimator head", "Generalized Advantage Estimation (GAE)", "TD residuals: delta_t = r_t + gamma V - V"], '#FFFFFF', BORDER_BLUE, title_color=NAVY)

    draw_box(ax, (0.06, 0.22), 0.40, 0.11, "3. Clipped Surrogate Objective", 
             ["L_clip(theta) = min(rho_t A_t, clip(rho_t, 1-eps, 1+eps) A_t)", "Value loss MSE + Entropy bonus", "KL divergence regularization to frozen base"], '#FFFFFF', BORDER_BLUE, title_color=NAVY)

    draw_box(ax, (0.06, 0.08), 0.40, 0.10, "4. Parameter Optimization", 
             ["Updates: Qwen LoRA + Projection + Value Head", "GAT encoder strictly frozen"], '#FFFFFF', BORDER_BLUE, title_color=NAVY)

    draw_arrow(ax, (0.26, 0.52), (0.26, 0.48), width=1.5)
    draw_arrow(ax, (0.26, 0.37), (0.26, 0.33), width=1.5)
    draw_arrow(ax, (0.26, 0.22), (0.26, 0.18), width=1.5)

    # Lane 2: GRPO (Right Column)
    layer_grpo = FancyBboxPatch((0.52, 0.06), 0.44, 0.63, boxstyle="round,pad=0.01",
                                facecolor='#F5F3FF', edgecolor='#C4B5FD', linewidth=1.2, zorder=1)
    ax.add_patch(layer_grpo)
    ax.text(0.54, 0.66, "PATHWAY B: GROUP RELATIVE POLICY OPTIMIZATION (GRPO)", fontsize=9.5, fontweight='bold', color=PURPLE)

    draw_box(ax, (0.54, 0.52), 0.40, 0.11, "1. Candidate Group Sampling", 
             ["Sample G=4 candidate action/responses", "All sampled from identical state S_t"], '#FFFFFF', BORDER_PURPLE, title_color=PURPLE)

    draw_box(ax, (0.54, 0.37), 0.40, 0.11, "2. Parallel Simulator Scoring", 
             ["Evaluate each candidate on identical seed", "Compute simulator mastery + judge bonus", "No Critic or Value Network required"], '#FFFFFF', BORDER_PURPLE, title_color=PURPLE)

    draw_box(ax, (0.54, 0.22), 0.40, 0.11, "3. Group Normalized Advantage", 
             ["A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)", "Relative baseline across candidate group", "KL divergence regularization to frozen base"], '#FFFFFF', BORDER_PURPLE, title_color=PURPLE)

    draw_box(ax, (0.54, 0.08), 0.40, 0.10, "4. Episode Commitment & Updates", 
             ["Commit 1 sampled candidate to transition S_(t+1)", "Updates: Qwen LoRA + Projection only (no critic)"], '#FFFFFF', BORDER_PURPLE, title_color=PURPLE)

    draw_arrow(ax, (0.74, 0.52), (0.74, 0.48), width=1.5)
    draw_arrow(ax, (0.74, 0.37), (0.74, 0.33), width=1.5)
    draw_arrow(ax, (0.74, 0.22), (0.74, 0.18), width=1.5)

    # Route from Shared policy to PPO and GRPO
    draw_arrow(ax, (0.70, 0.77), (0.26, 0.63), "PPO rollout", width=1.8, color=NAVY, rad=-0.1)
    draw_arrow(ax, (0.80, 0.77), (0.74, 0.63), "GRPO sample group (G=4)", width=1.8, color=PURPLE, rad=0.1)

    plt.tight_layout()
    plt.savefig('.tmp_report/fig5_ppo_grpo_architecture.png', bbox_inches='tight', facecolor='white')
    plt.close()
    print("Fig 5 created successfully!")

if __name__ == '__main__':
    create_diagram_1()
    create_diagram_2()
    create_diagram_3()
    create_diagram_4()
    create_diagram_5()
