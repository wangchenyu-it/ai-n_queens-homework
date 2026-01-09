from __future__ import annotations
from dataclasses import dataclass, field
import heapq
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass(order=True)
class _PQItem:
    """
    Priority queue item for A*.
    Ordered by (f, tie) only; state is excluded from comparisons.
    """
    f: float
    tie: int
    state: Any = field(compare=False)


@dataclass
class AStarResult:
    found: bool
    path: List[Any]
    cost: int
    expanded: int
    generated: int
    max_frontier: int
    time_sec: float


def reconstruct_path(
    goal_state: Any,
    state_key: Callable[[Any], Any],
    parent: Dict[Any, Any],
) -> List[Any]:
    """
    Reconstructs path from start to goal using parent pointers stored by key.
    """
    path = [goal_state]
    k = state_key(goal_state)
    while k in parent:
        prev = parent[k]
        path.append(prev)
        k = state_key(prev)
    path.reverse()
    return path


def astar(
    start_state: Any,
    is_goal: Callable[[Any], bool],
    successors: Callable[[Any], Iterable[Tuple[Any, int]]],
    heuristic: Callable[[Any], float],
    state_key: Callable[[Any], Any],
) -> AStarResult:
    """
    A* Search with:
    - Duplicate elimination (closed set + best_g)
    - NO reopening: once a state is moved to explored/closed, we never reinsert it.

    The algorithm is generic: it works for any problem that provides:
      - start_state
      - goal test
      - successor generator returning (next_state, step_cost)
      - heuristic h(state)
      - state_key(state): hashable representation for duplicate detection
    """
    t0 = time.perf_counter()

    # Priority queue (min-heap) for frontier
    frontier: List[_PQItem] = []
    tie = 0

    # explored (closed set): keys of states that were expanded
    explored: set[Any] = set()

    # best_g: best path-cost found so far for states that are NOT closed.
    # (we never update/insert if already in explored => "no reopening")
    best_g: Dict[Any, int] = {}

    # Parent pointers for path reconstruction: parent[key(child)] = parent_state
    parent: Dict[Any, Any] = {}

    start_k = state_key(start_state)
    best_g[start_k] = 0

    heapq.heappush(frontier, _PQItem(f=heuristic(start_state), tie=tie, state=start_state))
    tie += 1

    expanded = 0
    generated = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))

        current = heapq.heappop(frontier).state
        ck = state_key(current)

        # If current was already closed (or became stale), skip it
        if ck in explored:
            continue

        # If ck is missing from best_g, it means this entry is stale (outdated)
        if ck not in best_g:
            continue

        g_current = best_g[ck]

        # Goal test
        if is_goal(current):
            path = reconstruct_path(current, state_key, parent)
            t1 = time.perf_counter()
            return AStarResult(
                found=True,
                path=path,
                cost=g_current,
                expanded=expanded,
                generated=generated,
                max_frontier=max_frontier,
                time_sec=t1 - t0,
            )

        # Move to explored/closed
        explored.add(ck)
        expanded += 1

        # Expand successors
        for nxt, step_cost in successors(current):
            generated += 1
            nk = state_key(nxt)

            # No reopening: ignore anything already closed
            if nk in explored:
                continue

            new_g = g_current + step_cost
            old_g = best_g.get(nk)

            # Duplicate elimination in frontier:
            # keep only the best g so far for the same key
            if old_g is None or new_g < old_g:
                best_g[nk] = new_g
                parent[nk] = current
                f = new_g + heuristic(nxt)
                heapq.heappush(frontier, _PQItem(f=f, tie=tie, state=nxt))
                tie += 1

    # Failure
    t1 = time.perf_counter()
    return AStarResult(
        found=False,
        path=[],
        cost=-1,
        expanded=expanded,
        generated=generated,
        max_frontier=max_frontier,
        time_sec=t1 - t0,
    )
