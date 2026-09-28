def local_subgraph(kg, current_concept, hops=1):
    if current_concept not in kg.concepts: raise ValueError(f"Unknown concept {current_concept}")
    selected, frontier = {current_concept}, {current_concept}
    for _ in range(max(0, hops)):
        nxt = set().union(*(kg.neighbors(n) for n in frontier)) - selected if frontier else set()
        selected |= nxt
        frontier = nxt
    nodes = [kg.nodes[n] for n in sorted(selected)]
    edges = sorted(e for e in kg.edges if e[0] in selected and e[2] in selected)
    return {"nodes": nodes, "edges": edges, "current_concept_id": current_concept}
