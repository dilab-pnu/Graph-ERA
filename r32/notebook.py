"""Persistent observed graph and semantic action history, local to one question."""

from .graph import key, dump
from .values import definitions


class Notebook:
    def __init__(self, ev):
        self.ev = ev
        self.rows = {}
        self.history = []
        self.outcomes = {}
        self.seen = set()
        self.progress = set()
        self.linked = set()
        self.blocked = {}
        self.declined = set()
        # Snapshot results outlive the current no-progress cycle.
        self.memory = {}

    def reset_stalls(self):
        self.outcomes.clear()
        self.blocked.clear()
        self.declined.clear()

    def observe(self, action, execute):
        token = key(action)
        result = self.memory.get(token)
        if result is not None:
            ref = result.get("ref")
            if not ref or self.ev.active(ref):
                return dict(result, cached=True, skipped=token in self.blocked)
        result = execute(self.ev, action)
        if (action["tool"] not in ("mark", "recall", "next_page")
                and result["status"] in ("observed", "empty", "missing", "incompatible")):
            self.memory[token] = result
        return result

    def note_links(self, pairs):
        # Relabelling or dropping and re-adding a link is not progress.
        if pairs - self.linked:
            self.reset_stalls()
            self.linked.update(pairs)

    def row(self, r):
        if r not in self.rows:
            f = self.ev.facts[r]
            if f["kind"] == "node":
                row = dict(label=f["label"], types=f["types"], sources=f["sources"],
                           routes=self.ev.g.menu(r), numeric=list(definitions(self.ev.g, f)))
            elif f["kind"] == "edge":
                row = dict(link=[f["src"], f["relation"], f["dst"]], directed=f["directed"])
            elif f["kind"] == "set":
                row = dict(size=f["size"], complete=f["complete"], action=f["action"])
            else:
                row = dict(result=f["result"], inputs=f["inputs"])
            if f.get("props"):
                row["properties"] = {
                    k: v if len(dump(v)) <= 240 else {"preview": dump(v)[:180], "inspect": r}
                    for k, v in f["props"].items()
                }
            self.rows[r] = row
        return self.rows[r]

    def view(self, pinned=()):
        # Keep routes and values together even when the original page has disappeared.
        # Prefer kept facts and recent observations; older facts remain addressable.
        ev = self.ev
        refs = list(dict.fromkeys(list(pinned)
            + [h for h, role in ev.marks.items() if role in ("keep", "counter")]
            + list(reversed(ev.touched))
            + list(reversed(ev.facts))
        ))
        limit = max(12 * ev.size, len(set(pinned)))
        active = [r for r in refs if ev.active(r)]
        return dict(facts={r: self.row(r) for r in active[:limit]},
                    unavailable=[z["action"] for z in self.memory.values()
                                 if z["status"] in ("missing", "incompatible")],
                    sets={s: ev.scope_info(s) for s in ev.sets if ev.active(s)},
                    blocked=list(self.blocked.values()),
                    older_available_by_recall=max(0, len(active)-limit),
                    recent=self.history[-ev.size:])

    def update(self, action, result):
        # New handles or prose alone are not evidence. A new page, proof, set membership
        # or computation can matter even when all of its endpoints were seen previously.
        ev = self.ev
        event = dict(action=action, ref=result.get("ref"), status=result.get("status"))
        if result.get("cached") or ("error" in result and key(action) in self.blocked):
            self.history.append(dict(event, cached=bool(result.get("cached"))))
            token = key(action)
            if token not in self.blocked:
                self.blocked[token] = action
                return "reassess"
            if token in self.declined:
                return "synthesize"
            self.declined.add(token)
            return "reassess"
        if "error" in result:
            event["error"] = result["error"]
            signature = ["error", action, result["error"]]
        elif "records" in result:
            event["members"] = [r["ref"] for r in result["records"]]
            # Two empty filters can rule out different hypotheses. In contrast, two
            # rephrasings with identical ranked hits do not establish anything new.
            scope = None if action["tool"] == "search" else action
            signature = ["members", scope, result["members_digest"],
                         result["complete"], result["offset"]]
        elif result.get("kind") == "derived":
            signature = ["calculation", action, result["result"]]
        else:
            signature = result
        self.history.append(event)
        new = ev.facts.keys() - self.seen
        self.seen.update(new)
        gains = set()
        for r in new:
            if r.startswith(("n:", "e:")):
                gains.add(r)
            elif r in ev.receipts:
                f = ev.facts[r]
                if f["kind"] == "derived":
                    gains.add(key([f["result"], sorted(ev.depends(r) - {r})]))
                elif f["complete"]:
                    gains.add(key([f["members_digest"], f["action"]["tool"]]))
        if "records" in result and result["records"]:
            gains.add(key(["page", result["members_digest"], result["offset"]]))
        if gains - self.progress:
            self.progress.update(gains)
            self.reset_stalls()
        token = key(signature)
        repeats = self.outcomes.get(token, 0)
        self.outcomes[token] = repeats + 1
        if repeats or "error" in result:
            self.blocked[key(action)] = action
            return "reassess"
        return "continue"
