"""Rollout collection connecting the graph policy to the learner simulator."""
from adaptive_tutor.graph.local_subgraph import local_subgraph
from adaptive_tutor.graph.node_features import build_node_features
from adaptive_tutor.graph.pyg_data import make_graph_data
from adaptive_tutor.training.ppo import compute_gae


def graph_embedding(policy, kg, state, history, config, device):
    local = local_subgraph(kg, state["current_concept_id"], config["kg"]["local_hops"])
    features = build_node_features(
        local, kg, state, history,
        config["features"]["response_time_scale_seconds"])
    graph = make_graph_data(local, features)
    return policy.graph_representation(graph.x.to(device), graph.edge_index.to(device),
                                       graph.current_index)


def collect_episode(policy, simulator, kg, initial_state, history, config,
                    device, episode_seed, progress_callback=None):
    """Collect one multi-turn generated-response trajectory and its GAE values."""
    policy.eval()
    current_state = simulator.reset(initial_state, history, seed=episode_seed)
    transitions, logs = [], []
    target = initial_state["current_concept_id"]
    for turn in range(config["ppo"]["episode_steps"]):
        if progress_callback:
            progress_callback(turn + 1, "generating")
        current_history = simulator.history
        representation = graph_embedding(policy, kg, current_state, current_history,
                                         config, device)
        sampled = policy.sample(representation, current_state, seed=episode_seed + turn)
        next_state, reward, _done, info = simulator.step(
            sampled["action"], sampled["response"], target_concept_id=target)
        if progress_callback:
            progress_callback(turn + 1, "complete")
        sampled.update({"reward": float(reward),
                        "done": turn == config["ppo"]["episode_steps"] - 1,
                        "info": info})
        transitions.append(sampled)
        logs.append(info)
        current_state = next_state
    advantages, returns = compute_gae(
        transitions, config["ppo"]["gamma"], config["ppo"]["gae_lambda"])
    return transitions, advantages, returns, logs
