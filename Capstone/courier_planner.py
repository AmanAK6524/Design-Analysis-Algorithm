from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Tuple


@dataclass
class Parcel:
    parcel_id: str
    destination: str
    weight: int
    value: int
    priority: int = 1  # Higher = more urgent

    @property
    def density(self) -> float:
        return self.value / self.weight if self.weight > 0 else float("inf")


# ---------------------------------------------------------
# 1. SORTING: Merge Sort (O(n log n) time, O(n) space)
# ---------------------------------------------------------
def merge_sort_parcels(parcels: List[Parcel], key_fn) -> List[Parcel]:
    if len(parcels) <= 1:
        return parcels[:]
    mid = len(parcels) // 2
    left = merge_sort_parcels(parcels[:mid], key_fn)
    right = merge_sort_parcels(parcels[mid:], key_fn)
    return _merge(left, right, key_fn)


def _merge(left: List[Parcel], right: List[Parcel], key_fn) -> List[Parcel]:
    merged: List[Parcel] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key_fn(left[i]) >= key_fn(right[j]):  # Descending order
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# ---------------------------------------------------------
# 2. DYNAMIC PROGRAMMING: 0/1 Knapsack (O(n * W))
# ---------------------------------------------------------
def optimize_packing_dp(parcels: List[Parcel], capacity: int) -> Tuple[int, int, List[Parcel]]:
    """
    Selects a subset of parcels maximizing total value within `capacity`.
    Returns: (max_value, total_weight, selected_parcels)
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = parcels[i - 1].weight
        v_i = parcels[i - 1].value
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if w_i <= w:
                candidate = dp[i - 1][w - w_i] + v_i
                if candidate > dp[i][w]:
                    dp[i][w] = candidate

    # Backtrack to recover chosen parcels
    selected: List[Parcel] = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen = parcels[i - 1]
            selected.append(chosen)
            w -= chosen.weight

    selected.reverse()
    total_weight = sum(p.weight for p in selected)
    return dp[n][capacity], total_weight, selected


# ---------------------------------------------------------
# 3. GRAPH ALGORITHM: Dijkstra's Shortest Path
# ---------------------------------------------------------
Graph = Dict[str, List[Tuple[str, float]]]


def dijkstra_shortest_paths(
    graph: Graph, start: str
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """
    Computes shortest path distances and parent pointers from `start`.
    """
    dist: Dict[str, float] = {node: math.inf for node in graph}
    parent: Dict[str, str] = {}
    dist[start] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, start)]

    while pq:
        curr_d, u = heapq.heappop(pq)
        if curr_d > dist[u]:
            continue
        for v, weight in graph.get(u, []):
            new_d = curr_d + weight
            if new_d < dist[v]:
                dist[v] = new_d
                parent[v] = u
                heapq.heappush(pq, (new_d, v))

    return dist, parent


def reconstruct_path(parent: Dict[str, str], start: str, target: str) -> List[str]:
    if start == target:
        return [start]
    path = [target]
    curr = target
    while curr in parent:
        curr = parent[curr]
        path.append(curr)
        if curr == start:
            break
    path.reverse()
    return path if path and path[0] == start else []


# ---------------------------------------------------------
# 4. APPROXIMATION: Metric TSP 2-Approximation via MST
# ---------------------------------------------------------
def prim_mst(nodes: List[str], dist_matrix: Dict[str, Dict[str, float]]) -> Dict[str, List[str]]:
    """
    Builds a Minimum Spanning Tree over `nodes` using Prim's algorithm.
    """
    if not nodes:
        return {}
    root = nodes[0]
    visited = {root}
    mst_adj: Dict[str, List[str]] = {node: [] for node in nodes}
    edges: List[Tuple[float, str, str]] = []

    for v in nodes:
        if v != root:
            heapq.heappush(edges, (dist_matrix[root][v], root, v))

    while edges and len(visited) < len(nodes):
        w, u, v = heapq.heappop(edges)
        if v in visited:
            continue
        visited.add(v)
        mst_adj[u].append(v)
        mst_adj[v].append(u)
        for nxt in nodes:
            if nxt not in visited:
                heapq.heappush(edges, (dist_matrix[v][nxt], v, nxt))

    return mst_adj


def approximate_delivery_tour(
    graph: Graph, depot: str, stops: List[str]
) -> Tuple[float, List[str], List[str]]:
    """
    Generates an approximate delivery route starting and ending at `depot`
    covering unique `stops` using shortest-path metric + MST preorder walk.
    Returns: (approx_total_cost, stop_sequence, full_road_path)
    """
    targets = [depot] + [s for s in dict.fromkeys(stops) if s != depot]

    # Build all-pairs shortest path metric and parent maps among targets
    dist_matrix: Dict[str, Dict[str, float]] = {u: {} for u in targets}
    parents_from: Dict[str, Dict[str, str]] = {}

    for u in targets:
        d_map, p_map = dijkstra_shortest_paths(graph, u)
        parents_from[u] = p_map
        for v in targets:
            dist_matrix[u][v] = d_map[v]

    mst_adj = prim_mst(targets, dist_matrix)

    # Preorder DFS traversal of MST (2-approximation for metric TSP)
    preorder: List[str] = []
    seen = set()

    def dfs(u: str) -> None:
        seen.add(u)
        preorder.append(u)
        for nxt in mst_adj[u]:
            if nxt not in seen:
                dfs(nxt)

    dfs(depot)
    tour_stops = preorder + [depot]

    # Expand consecutive stops into actual road nodes
    full_road_path: List[str] = []
    total_cost = 0.0

    for i in range(len(tour_stops) - 1):
        src, dst = tour_stops[i], tour_stops[i + 1]
        leg_cost = dist_matrix[src][dst]
        if math.isinf(leg_cost):
            raise ValueError(f"No path between '{src}' and '{dst}'.")
        total_cost += leg_cost
        segment = reconstruct_path(parents_from[src], src, dst)
        if i > 0 and segment:
            segment = segment[1:]
        full_road_path.extend(segment)

    return total_cost, tour_stops, full_road_path


# ---------------------------------------------------------
# END-TO-END COURIER PLANNER SIMULATION
# ---------------------------------------------------------
def plan_courier_dispatch(
    road_network: Graph, depot: str, parcels: List[Parcel], vehicle_capacity: int
) -> None:
    print("=== 1. PARCELS SORTED BY VALUE-TO-WEIGHT DENSITY (MERGE SORT) ===")
    sorted_parcels = merge_sort_parcels(
        parcels, key_fn=lambda p: (p.density, p.priority, p.value)
    )
    for p in sorted_parcels:
        print(
            f"  {p.parcel_id} -> {p.destination} | weight={p.weight}kg, "
            f"value={p.value}, density={p.density:.2f}"
        )

    print(f"\n=== 2. OPTIMIZED PACKING PLAN (0/1 KNAPSACK, CAP={vehicle_capacity}kg) ===")
    max_val, used_wt, packed = optimize_packing_dp(sorted_parcels, vehicle_capacity)
    for p in packed:
        print(f"  PACKED {p.parcel_id} for {p.destination} (wt={p.weight}kg, val={p.value})")
    print(f"  Total Packed Weight: {used_wt}/{vehicle_capacity} kg | Total Value: {max_val}")

    delivery_stops = [p.destination for p in packed]
    print("\n=== 3 & 4. ROUTE GENERATION (DIJKSTRA + MST 2-APPROXIMATION) ===")
    approx_dist, stop_order, road_route = approximate_delivery_tour(
        road_network, depot, delivery_stops
    )
    print(f"  Stop Order : {' -> '.join(stop_order)}")
    print(f"  Road Path  : {' -> '.join(road_route)}")
    print(f"  Approx Cost: {approx_dist:.1f} units")


if __name__ == "__main__":
    city_graph: Graph = {
        "Hub": [("N1", 4.0), ("N2", 2.0), ("N3", 7.0)],
        "N1": [("Hub", 4.0), ("N2", 1.0), ("StopA", 5.0)],
        "N2": [("Hub", 2.0), ("N1", 1.0), ("StopA", 8.0), ("StopB", 4.0)],
        "N3": [("Hub", 7.0), ("StopB", 2.0), ("StopC", 3.0)],
        "StopA": [("N1", 5.0), ("N2", 8.0), ("StopC", 4.0)],
        "StopB": [("N2", 4.0), ("N3", 2.0), ("StopC", 6.0)],
        "StopC": [("N3", 3.0), ("StopA", 4.0), ("StopB", 6.0)],
    }

    incoming_parcels = [
        Parcel("P1", "StopA", weight=4, value=40, priority=2),
        Parcel("P2", "StopB", weight=5, value=55, priority=3),
        Parcel("P3", "StopC", weight=3, value=36, priority=2),
        Parcel("P4", "StopA", weight=6, value=42, priority=1),
        Parcel("P5", "StopB", weight=2, value=24, priority=3),
    ]

    plan_courier_dispatch(
        road_network=city_graph,
        depot="Hub",
        parcels=incoming_parcels,
        vehicle_capacity=10,
    )