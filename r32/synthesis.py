"""Assemble the exposed support for one decision; no answer editing or reviewing."""

from .graph import key, require


def record(ev, ref):
    fact = ev.visible(ref)
    if fact["kind"] in ("set", "derived"):
        require(key(fact) == ev.receipt_hashes.get(ref), "Operation receipt mismatch")
    else:
        require(fact == ev.g[ref], "Snapshot mismatch")
    return fact


def sources(ev, refs):
    ids = set().union(*(ev.depends(r) for r in refs))
    require(all(ev.active(r) for r in ids), "Inactive evidence")
    return {r: record(ev, r) for r in sorted(ids)}


class EvidencePacket:
    def __init__(self, ev, question, needs):
        self.ev, self.question, self.needs = ev, question, needs
        self.links = {}
        self.assessment = {}
        self.absences = {}

    def note(self, result):
        if result.get("status") == "missing":
            ref, field = result["ref"], result["field"]
            self.absences[ref, field] = dict(ref=ref, field=field)

    def update(self, changes):
        links = self.links.copy()
        states = self.assessment.copy()
        for change in changes:
            n, role = change["need"], change["role"]
            subject = change.get("subject","")
            require(not subject or self.ev.active(subject), "Use an observed subject")
            require(n in self.needs, "Unknown need ID")
            for r in change["refs"]:
                if role == "remove":
                    links.pop((n, subject, r), None)
                else:
                    require(self.ev.active(r), "Use only active observations")
                    links[n, subject, r] = role
            states[n] = dict(state=change["state"], gap=change["gap"])
        self.links, self.assessment = links, states

    def coverage(self):
        rows = {n: dict(self.assessment.get(n, dict(state="open", gap="")),
                        direct=[], indirect=[], context=[], counter=[]) for n in self.needs}
        for (n, subject, r), role in self.links.items():
            if self.ev.active(r) and (not subject or self.ev.active(subject)):
                rows[n][role].append(r)
        for row in rows.values():
            linked = row["direct"] + row["indirect"] + row["context"] + row["counter"]
            sources = {s for r in linked for s in self.ev.origins.get(r, ())}
            sources.update(self.ev.sets.keys() & set(linked))
            if sources:
                row["sets"] = sorted(s for s in sources if self.ev.active(s))
            if not row["direct"] and row["state"] == "supported":
                row["state"] = "open"
        return rows

    def pinned(self):
        return list(dict.fromkeys(h for _, subject, r in self.links
                                  for h in (subject, r) if h and self.ev.active(h)))

    def bindings(self, included):
        grouped = {}
        for (need, subject, ref), role in self.links.items():
            if included(ref) and (not subject or included(subject)):
                grouped.setdefault((need, subject, role), []).append(ref)
        return [dict(need=n, subject=s, role=role, refs=refs)
                for (n,s,role), refs in grouped.items()]

    def packet(self):
        # The investigation keeps its decisions for audit, not for the answer model.
        ev = self.ev
        rows = self.coverage()
        selected = {n: v["direct"] for n, v in rows.items() if v["direct"]}
        counters = {r for row in rows.values() for r in row["counter"]}
        counters.update(r for r, role in ev.marks.items() if role == "counter" and ev.active(r))

        # A margin applies an interpretation of the request, unlike a measured
        # quantity. Keep its operands but not this verdict or its descendants.
        judgments = {r for r, receipt in ev.receipts.items()
                     if receipt["action"]["tool"] == "margin"}
        facts = {}
        for r in sorted(ev.facts):
            if not ev.active(r) or not judgments.isdisjoint(ev.depends(r)):
                continue
            facts[r] = record(ev, r)
        for r in sorted(facts.keys() & ev.sets.keys()):
            pop = ev.sets[r]
            members = {h: sorted(e for e in pop.via.get(h, ()) if e in facts)
                       for h in sorted(facts.keys() & set(pop.refs))}
            facts[r] = dict(facts[r], observed_members=members, page_scope=ev.scope_info(r))

        return dict(question=self.question, requirements=self.needs,
                    bindings=self.bindings(facts.__contains__),
                    missing=[v for v in self.absences.values() if v["ref"] in facts],
                    evidence=facts, scope=ev.g.meta["scope"],
                    selected=selected, coverage=rows, counter=sorted(counters))


def independent(packet):
    """No draft, verdict, recommendation or free-text gap crosses this boundary."""
    return {k: packet[k] for k in ("question", "scope", "requirements", "evidence",
                                    "bindings", "missing") if k in packet}
