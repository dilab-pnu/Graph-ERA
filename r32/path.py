"""Exact search on the product of the graph and a repeated path pattern."""

from decimal import Decimal
from heapq import heappush, heappop
from .graph import require
from .values import quantity, convert, decimal


def shortest(g, start, goal, pattern, weight=None, unit=None):
    require(pattern, "Specify a nonempty step pattern and direction")
    for step in pattern:
        require(step["side"] in ("out", "in", "both", "any"), "Invalid direction")
        if step["relation"] != "*":
            require(
                any(x.get("relation") == step["relation"] for x in g.meta["schema"]),
                "Unknown relation",
            )
    if weight:
        # Dijkstra can stop at the goal only after non-negativity is guaranteed.
        # Check all permitted edge kinds, not just the returned path.
        metric = None
        for (ref,) in g.db.execute("SELECT ref FROM facts WHERE kind='edge'"):
            obj = g[ref]
            if not any(
                s["relation"] in ("*", obj["relation"])
                and (s["side"] == "any" or (s["side"] == "both") != obj["directed"])
                for s in pattern
            ):
                continue
            q = quantity(g, obj, weight)
            if metric is None:
                metric = q["metric"]
            require(
                metric == q["metric"]
                and convert(g, decimal(q["value"]), q["unit"], unit) >= 0,
                "Inconsistent metric or negative cost",
            )
    origin = (start, 0)
    queue = [(Decimal(0), origin)]
    costs = {origin: Decimal(0)}
    parent = {origin: None}
    while queue:
        cost, state = heappop(queue)
        if cost != costs[state]:
            continue
        node, k = state
        if state == (goal, 0):
            path = [node]
            while parent[state] is not None:
                state, edge = parent[state]
                path.extend([edge, state[0]])
            path.reverse()
            if weight:
                return dict(
                    path=path,
                    steps=(len(path) - 1) // 2,
                    value=str(cost),
                    unit=unit,
                    metric=["minimum total", weight, pattern],
                    conditions={},
                    reachable=True,
                )
            return dict(
                path=path,
                steps=(len(path) - 1) // 2,
                value=(len(path) - 1) // (2 * len(pattern)),
                metric=["pattern repetitions", pattern],
                unit="1",
                conditions={},
                reachable=True,
            )
        match = pattern[k]
        for route in g.menu(node):
            if match["side"] not in ("any", route["side"]) or match["relation"] not in (
                "*",
                route["relation"],
            ):
                continue
            for dst, e in g.steps(node, route["relation"], route["side"]):
                other = (dst, (k + 1) % len(pattern))
                if weight:
                    q = quantity(g, g[e], weight)
                    distance = cost + convert(g, decimal(q["value"]), q["unit"], unit)
                else:
                    distance = cost + 1
                if other not in costs or distance < costs[other]:
                    costs[other] = distance
                    parent[other] = (state, e)
                    heappush(queue, (distance, other))
    return dict(reachable=False, path=[], exhausted=True)
