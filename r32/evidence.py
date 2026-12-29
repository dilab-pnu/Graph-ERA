"""One investigation's evidence. A page is never the population of a query."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from .graph import require, key, dump
from .values import arithmetic, quantity, convert, decimal, compare, definitions, margin
from .path import shortest


@dataclass
class Population:
    refs: tuple
    complete: bool
    via: dict


class Evidence:
    def __init__(self, graph, search, page=8, question=""):
        self.g = graph
        self.question = question
        self.search = search
        require(page > 0, "Invalid page size")
        self.size = page
        self.sets = {}
        self.facts = {}
        self.touched = {}
        self.receipts = {}
        self.receipt_hashes = {}
        self.marks = {}
        self.cache = {}
        self.pages = set()
        self.missing = {}
        self.origins = {}

    def show(self, r):
        if r in self.facts:
            return self.facts[r]
        obj = self.g[r]
        self.facts[r] = obj
        return obj

    def visible(self, r):
        require(r in self.facts, "Use only observed IDs")
        return self.facts[r]

    def recall(self, text, offset):
        require(offset >= 0, "Invalid offset")
        matches = [
            r
            for r in reversed(self.facts)
            if text.casefold() in dump(self.facts[r]).casefold()
        ]
        return dict(
            total=len(matches),
            offset=offset,
            history=[
                dict(
                    ref=r,
                    role=self.marks.get(r),
                    active=self.active(r),
                    data=dump(self.facts[r])[:440],
                )
                for r in matches[offset : offset + self.size]
            ],
        )

    def related(self, packet):
        # Use identities across arbitrary types, not type-specific owner fields.
        def ends(f):
            return {f["src"], f["dst"]} if f["kind"] == "edge" else {f["ref"]}

        nodes = set().union(*(ends(f) for f in packet.values()))
        names = {
            self.facts[n]["label"].casefold()
            for n in nodes
            if n in self.facts
            and self.facts[n]["kind"] == "node"
            and self.facts[n]["label"]
        }
        result = {}
        for h, f in self.facts.items():
            if h in packet or f["kind"] not in ("edge", "node") or not self.active(h):
                continue
            if ends(f) & nodes or (
                f["kind"] == "node" and f["label"].casefold() in names
            ):
                result[h] = dict(
                    f,
                    props={
                        k: v if len(dump(v)) < 300 else dump(v)[:260] + "... [inspect]"
                        for k, v in f["props"].items()
                    },
                )
        return result

    def depends(self, ref):
        seen = set()
        stack = [ref]
        while stack:
            r = stack.pop()
            if r not in seen:
                seen.add(r)
                stack.extend(self.receipts.get(r, {}).get("inputs", []))
        return seen

    def active(self, r):
        self.visible(r)
        excluded = {h for h, role in self.marks.items() if role == "exclude"}
        if not excluded:
            return True
        for h in self.depends(r):
            if h in excluded:
                return False
            if h.startswith("e:"):
                edge = self.g[h]
                if excluded.intersection([edge["src"], edge["dst"]]):
                    return False
            if h in self.sets and (
                self.sets[h].complete or self.facts[h]["action"]["tool"] != "search"
            ):
                pop = self.sets[h]
                if not excluded.isdisjoint(pop.refs) or any(
                    not excluded.isdisjoint(edges) for edges in pop.via.values()
                ):
                    return False
                if any(
                    not excluded.isdisjoint((self.g[e]["src"], self.g[e]["dst"]))
                    for e in pop.refs
                    if e.startswith("e:")
                ):
                    return False
        return True

    def source(self, r):
        require(self.active(r), "Excluded input")
        if r in self.sets:
            return self.sets[r]
        require(self.facts[r]["kind"] in ("node", "edge"), "Need set or graph object")
        return Population((r,), True, {})

    def preview(self, r, offset=0, full=False):
        f = self.visible(r)
        if r in self.sets:
            return self.page(r, offset)
        if f["kind"] == "derived":
            return f
        props = f["props"]
        result = dict(f)
        if not full:
            result["props"] = {
                k: (v if len(dump(v)) < 300 else dump(v)[:260] + "... [inspect]")
                for k, v in props.items()
            }
        if f["kind"] == "node":
            routes = self.g.menu(r)
            result.update(
                routes=routes if full else routes[:self.size], route_count=len(routes)
            )
        else:
            for end in ("src", "dst"):
                self.show(f[end])
        result["fields"] = definitions(self.g, f)
        return result

    def scope_info(self, s):
        pop = self.sets[s]
        tool = self.facts[s]["action"]["tool"]
        total = len(pop.refs)
        viewed = sum(min(self.size, total-i) for ref, i in self.pages if ref == s)
        return dict(operation=tool, total=total, viewed=viewed, remaining=total-viewed,
                    complete=pop.complete, missing=self.missing.get(s, 0))

    def page(self, s, offset):
        require(s in self.sets and self.active(s), "Unknown or excluded set")
        pop = self.sets[s]
        require(0 <= offset < max(1, len(pop.refs)), "Outside result")
        require(offset % self.size == 0, "Unaligned page")
        self.pages.add((s, offset))
        batch = pop.refs[offset : offset + self.size]
        values = []
        for r in batch:
            self.origins.setdefault(r, set()).add(s)
            self.show(r)
            row = self.preview(r)
            if r in pop.via:
                witness = pop.via[r]
                row["via"] = witness[: self.size]
                row["via_count"] = len(witness)
                for edge in row["via"]:
                    self.show(edge)
            values.append(row)
        return dict(
            self.facts[s],
            records=values,
            offset=offset,
            next_offset=(
                offset + self.size if offset + len(batch) < len(pop.refs) else None
            ),
        )

    def save(self, a, inputs, *, refs=None, complete=True, via=None, result=None):
        h = key(a)
        if h not in self.cache:
            r = ("S" if refs is not None else "D") + str(len(self.cache) + 1)
            receipt = dict(action=a, inputs=inputs)
            if refs is not None:
                unique = tuple(dict.fromkeys(refs))
                self.sets[r] = Population(unique, complete, via or {})
                receipt["members_digest"] = key([unique, via or {}])
                data = dict(
                    kind="set",
                    size=len(unique),
                    complete=complete,
                    scope="snapshot" if complete else "candidates only",
                )
            else:
                data = dict(kind="derived", result=result)
            self.facts[r] = dict(ref=r, **data, **receipt)
            self.receipts[r] = receipt
            self.receipt_hashes[r] = key(self.facts[r])
            self.cache[h] = r
        return self.preview(self.cache[h])

    def value(self, r, field):
        require(self.active(r), "Excluded value")
        if r in self.receipts:
            v = self.facts[r].get("result", {})
            require("metric" in v and "value" in v, "Not a derived quantity")
            return v
        return quantity(self.g, self.facts[r], field)

    def filter(self, p, a):
        out = []
        unknown = 0
        for r in p.refs:
            obj = self.g[r]
            k = a["field"]
            op = a["operator"]
            if a["target"] == "attribute" and obj["props"].get(k) is None:
                unknown += 1
                continue
            if (
                a["target"] == "attribute"
                and definitions(self.g, obj).get(k, {}).get("kind") == "number"
            ):
                try:
                    q = quantity(self.g, obj, k)
                except (KeyError, ValueError):
                    unknown += 1
                    continue
                x = decimal(q["value"])
                y = convert(self.g, decimal(a["value"]), a["unit"], q["unit"])
            else:
                require(
                    op in ("eq", "contains") and not a["unit"],
                    "Declare numeric metadata before ordering",
                )
                x = obj["props"][k] if a["target"] == "attribute" else obj[a["target"]]
                y = a["value"]
            if compare(x, op, y):
                out.append(r)
        return out, unknown

    def execute(self, a):
        tool = a["tool"]
        if tool == "recall":
            return self.recall(a["text"], a["offset"])
        if tool == "lookup":
            prefix = a["kind"][0] + ":"
            r = prefix + a["id"]
            if a["id"].startswith(prefix) and a["id"] in self.facts:
                require(r not in self.facts, "Ambiguous ID; inspect the observed reference")
                r = a["id"]
            self.show(r)
            return self.preview(r)
        if tool == "source":
            require(a["origin"], "Provide a source ID")
            return self.save(
                a,
                [],
                refs=[
                    r
                    for r in self.g.by_source(a["origin"])
                    if r.startswith(a["kind"][0] + ":")
                ],
            )
        if tool == "schema":
            rows = self.g.descriptions(a["type"])
            start = a["offset"]
            return dict(
                entries=rows[start : start + self.size],
                total=len(rows),
                descriptions=self.g.dictionary.get("definitions", {}).get(
                    a["type"], ""
                ),
                units=self.g.dictionary.get("units", {}),
            )
        if tool == "search":
            ranks = self.search(self.g, a["query"])
            view = self.save(a, [], refs=ranks, complete=False)
            view["ranks"] = {f["ref"]: ranks[f["ref"]] for f in view["records"]}
            return view
        if tool == "find":
            if a["type"]:
                require(
                    any(
                        t.get("kind") == a["kind"] and t["type"] == a["type"]
                        for t in self.g.meta["schema"]
                    ),
                    "Unknown type. Inspect schema before inferring absence.",
                )
            return self.save(a, [], refs=self.g.find(a["kind"], a["type"], a["label"],
                                                     a.get("match", "exact")))
        if tool == "next_page":
            s = a["set"]
            require(s in self.sets and self.active(s), "Use an active S result, not a node")
            cursor = self.scope_info(s)
            require(cursor["remaining"] > 0, "No unread page in this set")
            return self.page(s, cursor["viewed"])
        if tool == "inspect":
            require(not a.get("offset") and a["ref"] not in self.sets,
                    "Use next_page(set) on the S result, not an object offset")
            return self.preview(a["ref"], full=True)
        if tool == "mark":
            for r in a["refs"]:
                self.visible(r)
            for r in a["refs"]:
                if a["role"] == "restore":
                    self.marks.pop(r, None)
                else:
                    self.marks[r] = a["role"]
            return dict(marks=dict(self.marks))
        if tool in ("shortest", "min_cost"):
            ids = [a["start"], a["goal"]]
            require(
                all(self.active(r) and self.facts[r]["kind"] == "node" for r in ids),
                "Need two active nodes",
            )
            require(tool == "shortest" or a["weight"], "A cost field is required")
            route = shortest(self.g, *ids, a["pattern"], a.get("weight"), a.get("unit"))
            for r in route["path"]:
                self.show(r)
            return self.save(a, list(dict.fromkeys(ids + route["path"])), result=route)
        if tool == "join":
            x, y = a["left"], a["right"]
            p, q = self.source(x), self.source(y)
            result = {
                "union": set.union,
                "intersection": set.intersection,
                "difference": set.difference,
            }[a["op"]](set(p.refs), set(q.refs))
            return self.save(
                a, [x, y], refs=sorted(result), complete=p.complete and q.complete
            )
        if tool == "math":
            x, y = a["baseline"], a["target"]
            result = arithmetic(
                self.g,
                a["op"],
                self.value(x, a["baseline_field"]),
                self.value(y, a["target_field"]),
                basis=a["basis"],
            )
            return self.save(a, [x, y], result=result)
        r = a["ref"]
        if tool in ("quantity", "convert", "complement", "margin"):
            val = self.value(r, a["field"])
            if tool == "convert":
                val = arithmetic(self.g, "convert", val, unit=a["unit"])
            if tool == "complement":
                val = arithmetic(self.g, "complement", val)
            if tool == "margin":
                val = margin(self.g, self.question, val, a["criterion"], a["unit"])
            return self.save(a, [r], result=val)
        p = self.source(r)
        if tool in ("walk", "degree"):
            rel, side = a["relation"], a["side"]
            patterns = [v for v in self.g.meta["schema"] if v.get("relation") == rel]
            require(patterns, "Unknown relation; use the route names on the origin")
            require(any((side == "both") != v["directed"] for v in patterns),
                    "Direction incompatible with relation")
            if r.startswith("n:"):
                tags = self.facts[r]["types"]
                allowed = ("start", "end") if side == "both" else (
                    "start" if side == "out" else "end",
                )
                require(any((side == "both") != v["directed"]
                            and any(not tags or set(tags).intersection(v[k]) for k in allowed)
                            for v in patterns),
                        "Wrong endpoint type or direction. Available: " + dump(self.g.menu(r)))
            if tool == "degree":
                require(r.startswith("n:"), "Degree requires one observed node")
                steps = self.g.steps(r, rel, side)
                value = (sum(1 for _ in steps) if a["count"] == "edges"
                         else len({dest for dest, _ in steps}))
                return self.save(a, [r], result=dict(
                    metric=["degree", rel, side, a["count"]], value=value,
                    unit="1", conditions={}, scope="snapshot"))
            via = defaultdict(list)
            for src in p.refs:
                require(src.startswith("n:"), "Walk starts at nodes")
                for dest, edge in self.g.steps(src, rel, side):
                    via[dest if a["return"] == "nodes" else edge].append(edge)
            return self.save(
                a, [r], refs=sorted(via), via=dict(via), complete=p.complete
            )
        if tool == "endpoints":
            refs = []
            for h in p.refs:
                require(h.startswith("e:"), "Need edges")
                refs.append(self.g[h][a["side"]])
            return self.save(a, [r], refs=refs, complete=p.complete)
        if tool == "filter":
            refs, unknown = self.filter(p, a)
            answer = self.save(a, [r], refs=refs, complete=p.complete and not unknown)
            self.missing[answer["ref"]] = unknown
            return dict(answer, missing=unknown)
        if tool == "count":
            require(r in self.sets, "Count an identified set, not a single object")
            require(
                p.complete,
                "Incomplete population; do not infer a total from ranked hits",
            )
            return self.save(
                a,
                [r],
                result=dict(
                    metric="cardinality", value=len(p.refs), unit="1", conditions={}
                ),
            )
        if tool == "group":
            require(p.complete, "Incomplete group population")
            groups = Counter()
            for h in p.refs:
                row = self.g[h]
                if a["by"] == "attribute":
                    v = row["props"][a["field"]]
                    require(isinstance(v, str), "Grouping requires a categorical field")
                else:
                    require(row["kind"] == "edge", "Endpoint grouping requires edges")
                    v = row[a["by"]]
                groups[v] += 1
            counts = sorted(groups.items(), key=lambda item: (-item[1], item[0]))
            return self.save(
                a,
                [r],
                result=dict(
                    groups=counts, top=[k for k, n in counts if n == counts[0][1]]
                ),
            )
        if tool == "extreme":
            require(p.complete and p.refs, "Need nonempty complete population")
            values = [quantity(self.g, self.g[h], a["field"]) for h in p.refs]
            base = values[0]
            require(
                all(v["metric"] == base["metric"] for v in values),
                "Incomparable metrics",
            )
            nums = [
                convert(self.g, decimal(v["value"]), v["unit"], base["unit"])
                for v in values
            ]
            best = (max if a["op"] == "max" else min)(nums)
            return self.save(
                a, [r], refs=[h for h, n in zip(p.refs, nums) if n == best]
            )
        raise ValueError("Unknown tool")
