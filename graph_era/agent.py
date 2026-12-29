"""Autonomous control over an evidence store; no domain router or prescribed graph walk."""

import json

from .dialogue import PLAN, REQUESTS, INVESTIGATE, signatures, decision
from .notebook import Notebook
from .values import MissingField, Incompatible
from .graph import key, require, dump
from .evidence import Evidence
from .journal import Journal, read
from .synthesis import EvidencePacket, sources
from .terminal import terminal, render, prose


def outcome(ev, packet, decision, instruction):
    if instruction is None:
        items = decision["items"]
        answer = prose(packet, items)
        returned = {r for item in items for r in item["refs"]}
    else:
        items = decision
        answer = render(packet, items)
        returned = {item["ref"] for item in items if "ref" in item}
    # Selection is investigation history, not a citation by the final reader.
    refs = set(returned)
    for ref in ev.sets.keys() & packet["evidence"].keys():
        for value in returned.intersection(packet["evidence"][ref]["observed_members"]):
            witnesses = packet["evidence"][ref]["observed_members"][value]
            if witnesses:
                refs.add(ref)
                refs.update(witnesses)
    return dict(status="answered" if items else "unresolved", answer=answer,
                resolution=decision["resolution"] if instruction is None else
                           ("exact_format" if items else "abstain"),
                coverage=packet["coverage"],
                items=items, selected=packet["selected"], requirements=packet["requirements"],
                sources=sources(ev, refs) if items else {}, counter=packet["counter"],
                reason="" if items else "No supported answer")


def stopped(needs, reason, interrupted=False):
    return dict(status="interrupted" if interrupted else "unresolved", answer="",
                items=[], selected={}, requirements=needs, sources={}, counter=[], reason=reason)


def observe(ev, action):
    try:
        result = ev.execute(action)
        for ref in [result.get("ref"), *(r["ref"] for r in result.get("records", []))]:
            if ref in ev.facts:
                ev.touched.pop(ref, None)
                ev.touched[ref] = None
        empty = result.get("size") == 0 or result.get("entries") == []
        return dict(result, status="empty" if empty else "observed")
    except MissingField as exc:
        # A full-set operation may encounter a member outside all viewed pages.
        ev.show(exc.details["ref"])
        return dict(status="missing", error=str(exc), action=action, **exc.details)
    except (Incompatible, ArithmeticError) as exc:
        return dict(status="incompatible", error=str(exc), action=action)
    except (OSError, RuntimeError) as exc:
        return dict(status="error", error=str(exc), action=action)
    except (ValueError, KeyError, TypeError) as exc:
        if action["tool"] == "search":
            raise
        return dict(status="invalid", error=str(exc), action=action)


class GraphERA:
    def __init__(self, question, g, search, model, log=None, page=8, *, output_instruction=None):
        require(question.strip(), "Missing question")
        self.q = question
        self.ev = Evidence(g, search, page, question)
        self.model = model
        self.log = Journal(log).write
        self.model.notify = self.log
        self.writer = EvidencePacket(self.ev, question, {})
        self.output_instruction = output_instruction
        self.book = Notebook(self.ev)
        self.grammar = decision(g)
        self.last = None
        self.log(
            "start",
            dict(
                question=question,
                output_instruction=output_instruction,
                graph=g.version,
                index=search.digest,
                page=page,
                model=getattr(model, "model", None),
                seed=getattr(model, "seed", None),
                high=getattr(model, "high", None),
            ),
        )

    def plan(self):
        def validate(d):
            rows = d["requirements"]
            require(all(n["request"].strip() for n in rows)
                    and len(set(map(key, rows))) == len(rows), "Distinct requests needed")
            return {f"N{i}": n for i, n in enumerate(rows, 1)}

        self.writer.needs = self.model.call(
            "plan", PLAN, dict(question=self.q), REQUESTS, validate
        )
        self.log("requirements", self.writer.needs)

    def context(self):
        w = self.writer
        ev = self.ev
        graph = ev.g.meta["schema"]
        tags = {r["type"] for r in graph if "type" in r}
        rels = {r["relation"] for r in graph if "relation" in r}
        return dict(
            question=self.q, requirements=w.needs, scope=ev.g.meta["scope"],
            types=sorted(tags), relations=sorted(rels),
            definitions=ev.g.dictionary.get("definitions", {}),
            coverage=w.coverage(), marks=ev.marks, previous=self.last,
            bindings=w.bindings(ev.active),
            **self.book.view(w.pinned()),
        )

    def choose(self, mode):
        ctx = self.context()
        grammar = self.grammar
        instruction = INVESTIGATE
        ctx["tools"] = signatures()
        if mode == "reassess":
            instruction += """
Only this branch stalled. Do not repeat blocked actions. Check open requirements
against sets, unread pages, alternative routes and deferred observations. Choose
a different useful action or finish if no further evidence is needed or reachable."""

        def validate(d):
            self.writer.update(d["bindings"])
            self.book.note_links(set(self.writer.links))
            return d

        role = "investigate" if mode == "continue" else mode
        return self.model.call(role, instruction, ctx, grammar, validate)

    def finish(self):
        packet = json.loads(dump(self.writer.packet()))
        self.log("selection", packet["selected"])
        if not packet["evidence"]:
            return stopped(self.writer.needs, "No active observations")
        items = terminal(self.model, packet, self.output_instruction)
        result = outcome(self.ev, packet, items, self.output_instruction)
        self.log("terminal", dict(packet=key(packet), items=items))
        return result

    def run(self):
        try:
            self.plan()
            action = dict(tool="search", query=self.q)
            while True:
                self.last = self.book.observe(action, observe)
                self.writer.note(self.last)
                self.log("observation", dict(action=action, result=self.last))
                mode = self.book.update(action, self.last)
                if mode != "continue":
                    self.log("stalled", dict(action=action, response=mode))
                if mode == "synthesize":
                    out = self.finish()
                    break
                d = self.choose(mode)
                self.log("choice", d)
                action = d["action"]
                if action["tool"] == "finish":
                    out = self.finish()
                    break
        except (ValueError, RuntimeError, OSError) as exc:
            out = stopped(self.writer.needs, f"{type(exc).__name__}: {exc}", interrupted=True)
        self.log("final", out)
        return out


def replay(path, g, search):
    """Verify actions, observed evidence and selected values without calling the LLM."""
    final = writer = packet = expected = resolved = None
    for event, data in read(path):
        require(final is None, "Events after final")
        if event == "start":
            require(writer is None and g.version == data["graph"]
                    and search.digest == data["index"], "Wrong snapshot")
            ev = Evidence(g, search, data["page"], data["question"])
            book = Notebook(ev)
            instruction = data["output_instruction"]
            writer = EvidencePacket(ev, data["question"], {})
            expected = dict(tool="search", query=data["question"])
        elif event == "requirements":
            writer.needs = data
        elif event == "observation":
            require(expected == data["action"] and packet is None, "Unexpected action")
            result = book.observe(expected, observe)
            writer.note(result)
            require(dump(result) == dump(data["result"]), "Observation mismatch")
            mode = book.update(expected, result)
            expected = None
        elif event == "choice":
            require(expected is None and packet is None, "Unexpected decision")
            writer.update(data["bindings"])
            book.note_links(set(writer.links))
            expected = data["action"]
        elif event == "stalled":
            require(mode == data["response"] and mode != "continue", "Changed recovery")
            if mode == "synthesize":
                expected = dict(tool="finish")
        elif event == "selection":
            require(expected and expected["tool"] == "finish" and packet is None,
                    "Unexpected selection")
            packet = writer.packet()
            require(packet["selected"] == data, "Changed support")
            expected = None
        elif event == "terminal":
            require(packet and packet["evidence"] and resolved is None
                    and data["packet"] == key(packet), "Wrong terminal packet")
            resolved = outcome(ev, packet, data["items"], instruction)
        elif event == "final":
            final = data
            if resolved is None:
                if final["status"] == "interrupted":
                    resolved = stopped(writer.needs, final["reason"], interrupted=True)
                else:
                    require(packet and not packet["evidence"], "Missing terminal")
                    resolved = stopped(writer.needs, "No active observations")
            require(dump(final) == dump(resolved), "Final output mismatch")
    require(writer is not None and final is not None, "Incomplete run")
    return final
