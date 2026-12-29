"""Read a local chat stream without saving reasoning text in the execution trace."""

import json
from difflib import SequenceMatcher
import os
import re
import time
from collections import deque


GUARD = {
    "json_whitespace": 4096,
    "reasoning_span": 8192,
    "field_span": 8192,
    "step": 256,
    "recurrence": {
        "version": 1,
        "blocks": [512, 2048, 8192],
        "gram": 5,
        "min_overlap": 0.90,
        "max_new_fraction": 0.01,
    },
}


class RepeatedOutput(ValueError):
    """The stream was closed before accepting a partial result."""


class PeriodicWindow:
    def __init__(self, kind, span):
        self.kind, self.span = kind, span
        self.tail = ""

    def feed(self, chunk):
        # Exact contiguous repeats only, never approximate similarity.
        step = GUARD["step"]
        offset = 0
        while offset < len(chunk):
            end = offset + self.span - len(self.tail)
            self.tail += chunk[offset:end]
            offset = end
            if len(self.tail) < self.span:
                break
            # At least three exact copies. The stride is not a limit on pattern length.
            period = self.tail.find(self.tail[: self.span // 2], 1)
            if (
                0 < period <= self.span // 3
                and self.tail[period:] == self.tail[:-period]
            ):
                return {"kind": self.kind, "span": self.span, "period": period}
            self.tail = self.tail[step:]


class Recurrence:
    """Conservative lexical stagnation check on reasoning only, not answer rows."""

    piece = re.compile(r"\w{1,128}|[^\w\s]")
    anchor = re.compile(r"\d|[=<>+\-/%^≤≥≠]|[A-Z]\w*[A-Z]|^(?:not|never|no|without)$")

    def __init__(self):
        self.config = GUARD["recurrence"]
        self.words = deque(maxlen=3 * max(self.config["blocks"]) + self.config["gram"])
        self.pending = ""
        self.count = 0

    def feed(self, chunk):
        # Hold a split word until the next delta. Decisions must not depend on SSE framing.
        text = self.pending + chunk
        self.pending = ""
        for match in self.piece.finditer(text):
            word = match.group()
            if (
                match.end() == len(text)
                and len(word) < 128
                and (word[-1].isalnum() or word[-1] == "_")
            ):
                self.pending = word
                break
            self.words.append(word)
            self.count += 1
            for size in self.config["blocks"]:
                if self.count >= 3 * size and self.count % size == 0:
                    loop = self.check(size)
                    if loop:
                        return loop

    def check(self, size):
        # Require three consecutive, mutually similar passages. Common boilerplate
        # alone should not outweigh new facts, even in a very long passage.
        n = self.config["gram"]
        words = list(self.words)[-3 * size :]
        first, middle, last = [words[i : i + size] for i in range(0, len(words), size)]
        if set(last).difference(first, middle):
            return

        def phrases(block):
            return set(zip(*(block[i:] for i in range(n))))

        a, b, c = map(phrases, (first, middle, last))
        shared = len(a & b & c) / max(len(a), len(b), len(c))
        if shared < self.config["min_overlap"]:
            return
        novel = c - a - b
        if len(novel) > len(c) * self.config["max_new_fraction"]:
            return
        if any(self.anchor.search(w) for gram in novel for w in gram):
            return
        return {
            "kind": "recurring_passages",
            "block": size,
            "overlap": round(shared, 4),
            "new_phrases": len(novel),
        }


class ClaimStream:
    """Watch completed lines, not SSE fragments. Never discard later rows with new evidence."""

    anchors = re.compile(
        r"\b[EDP][0-9a-f]+\b|[-+−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*[%°μa-zA-Z/]*|"
        r"\b(?:no|not|never|without|above|below|different|higher|lower)\b|[<>=≤≥]|"
        r"\b\w*[A-Z]\w*[A-Z]\w*\b"
    )

    def __init__(self):
        self.line = []
        self.recent = deque(maxlen=10)

    def feed(self, chunk):
        for part in chunk.splitlines(keepends=True):
            self.line.append(part)
            if not part.endswith(("\n", "\r")):
                continue
            line = " ".join("".join(self.line).split())
            self.line.clear()
            if not line:
                continue
            if len(line) > 2048:
                self.recent.clear()
                continue
            signature = self.anchors.findall(line)
            if self.recent and signature != self.recent[-1][1]:
                self.recent.clear()
            self.recent.append((line, signature))
            if len(self.recent) < self.recent.maxlen:
                continue
            lines = [x for x, _ in self.recent]
            if len(set(lines)) == 1:
                return dict(kind="duplicate_lines", lines=len(lines))
            if not re.search(r"\[[EDP][0-9a-f]+", line):
                continue
            scores = [
                SequenceMatcher(None, a, b, autojunk=False).ratio()
                for a, b in zip(lines, lines[1:])
            ]
            if min(scores) >= 0.8 and sum(scores) / len(scores) >= 0.91:
                return dict(
                    kind="stagnant_claims",
                    lines=len(lines),
                    similarity=round(sum(scores) / len(scores), 3),
                )


class Guard:
    def __init__(self):
        self.quoted = self.escaped = False
        self.prose = ClaimStream()
        self.stream = PeriodicWindow("exact_output", GUARD["field_span"])
        self.spaces = 0
        self.thought = PeriodicWindow("exact_reasoning", GUARD["reasoning_span"])
        self.recurrence = Recurrence()

    def content(self, chunk, prose=False):
        loop = self.stream.feed(chunk)
        if loop:
            return loop
        if prose:
            return self.prose.feed(chunk)
        # Whitespace in a quoted field is data, not JSON formatting.
        for ch in chunk:
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.quoted = False
            elif ch in " \n\t\r":
                self.spaces += 1
                if self.spaces >= GUARD["json_whitespace"]:
                    return {"kind": "json_whitespace", "span": self.spaces}
            else:
                self.spaces = 0
                self.quoted = ch == '"'

    def reasoning(self, chunk):
        return self.thought.feed(chunk) or self.recurrence.feed(chunk)


def read_stream(response, record, *, prose=False):
    guard = Guard()
    pieces = []
    start = time.monotonic()
    progress = os.getenv("GRAPH_ERA_PROGRESS") == "1"
    next_report = 32768
    record.update(finish="disconnected", usage=None, reasoning_chars=0, content_chars=0)
    for line in response:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if line.startswith(b"data:"):
            line = line[5:].strip()
        if line == b"[DONE]":
            break
        event = json.loads(line)
        if "error" in event:
            raise ValueError("server returned a generation error")
        if event.get("usage"):
            record["usage"] = event["usage"]
        if not event.get("choices"):
            continue
        choice = event["choices"][0]
        delta = choice.get("delta") or choice.get("message") or {}
        for name, value in delta.items():
            if not value or name not in (
                "content",
                "reasoning",
                "reasoning_content",
                "thinking",
            ):
                continue
            if not isinstance(value, str):
                raise ValueError("invalid stream fragment")
            if "first_delta_s" not in record:
                record["first_delta_s"] = round(time.monotonic() - start, 3)
            if name == "content":
                record["content_chars"] += len(value)
                loop = guard.content(value, prose)
                pieces.append(value)
            else:
                record["reasoning_chars"] += len(value)
                loop = guard.reasoning(value)
            if loop:
                record.update(finish="loop_guard", repetition=loop)
                if progress:
                    print("Loop guard:", json.dumps(loop), flush=True)
                raise RepeatedOutput(loop["kind"])
            total = record["reasoning_chars"] + record["content_chars"]
            if progress and total >= next_report:
                print(
                    "Stream chars:",
                    record["reasoning_chars"],
                    "reasoning,",
                    record["content_chars"],
                    "answer",
                    flush=True,
                )
                next_report = total + 32768
        if choice.get("finish_reason"):
            record["finish"] = choice["finish_reason"]
    if record["finish"] != "stop":
        raise ValueError("incomplete generation")
    return "".join(pieces)
