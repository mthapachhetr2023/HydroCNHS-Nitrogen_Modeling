"""Reproducible six-neighbor comparison networks."""

import random


def _connected(neighbors):
    reached = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for neighbor in neighbors[current] - reached:
            reached.add(neighbor)
            frontier.append(neighbor)
    return len(reached) == len(neighbors)


def random_six_regular_neighbors(agent_ids, seed, swaps_per_edge=20):
    """Randomize a connected six-regular ring through degree-preserving swaps."""
    agent_ids = list(agent_ids)
    n = len(agent_ids)
    if n < 8:
        raise ValueError("A simple six-regular graph requires at least 8 agents")
    rng = random.Random(seed)
    neighbors = [set() for _ in range(n)]
    edges = set()
    for i in range(n):
        for offset in (1, 2, 3):
            j = (i + offset) % n
            edge = tuple(sorted((i, j)))
            edges.add(edge)
            neighbors[i].add(j)
            neighbors[j].add(i)

    edge_list = list(edges)
    accepted = 0
    attempts = 0
    target = swaps_per_edge * len(edge_list)
    while accepted < target and attempts < 30 * target:
        attempts += 1
        ix, iy = rng.sample(range(len(edge_list)), 2)
        a, b = edge_list[ix]
        c, d = edge_list[iy]
        if len({a, b, c, d}) < 4:
            continue
        if rng.getrandbits(1):
            c, d = d, c
        first = tuple(sorted((a, c)))
        second = tuple(sorted((b, d)))
        if first in edges or second in edges:
            continue
        edges.remove(edge_list[ix])
        edges.remove(edge_list[iy])
        neighbors[a].remove(b)
        neighbors[b].remove(a)
        neighbors[c].remove(d)
        neighbors[d].remove(c)
        edges.add(first)
        edges.add(second)
        neighbors[a].add(c)
        neighbors[c].add(a)
        neighbors[b].add(d)
        neighbors[d].add(b)
        edge_list[ix], edge_list[iy] = first, second
        accepted += 1

    if accepted < target or not _connected(neighbors):
        raise RuntimeError("Could not construct a connected randomized six-regular graph")
    if any(len(adjacent) != 6 or i in adjacent
           for i, adjacent in enumerate(neighbors)):
        raise AssertionError("Invalid six-regular graph")
    return {
        agent_ids[i]: [agent_ids[j] for j in sorted(neighbors[i])]
        for i in range(n)
    }
