from typing import Any

import networkx as nx

from assistant.infra.schemas import Entity


def _add_entity(graph: nx.DiGraph, entity: Entity, chunk_id: str) -> None:
    node_id = entity.node_id
    if node_id not in graph:
        graph.add_node(node_id, type=entity.type, name=entity.name, sources=[chunk_id])
    elif chunk_id not in graph.nodes[node_id]["sources"]:
        graph.nodes[node_id]["sources"].append(chunk_id)

def _resolve_replacement_conflicts(
        graph: nx.DiGraph,
        nodes_in_replaced_by: set[tuple[str, str]],
        replaced_by_edges: dict[str, dict[str, Any]],
) -> None:
    for (subject_id, object_id) in nodes_in_replaced_by:
        forward = replaced_by_edges.get(subject_id, {}).get(object_id)
        reverse = replaced_by_edges.get(object_id, {}).get(subject_id)

        if forward is not None and reverse is not None:
            if forward["weight"] > reverse["weight"]:
                graph.add_edge(subject_id, object_id, **forward)
            elif forward["weight"] < reverse["weight"]:
                graph.add_edge(object_id, subject_id, **reverse)
            graph.graph["conflicts"] += 1
        elif forward is not None:
            graph.add_edge(subject_id, object_id, **forward)
        elif reverse is not None:
            graph.add_edge(object_id, subject_id, **reverse)