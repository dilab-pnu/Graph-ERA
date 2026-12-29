"""Adapt a one-line completion interface to Qwen chat, without choosing a graph action."""

import json
import re
import urllib.request

from graph_era.generation import read_stream

from . import qwen


def close_finish(raw, phase, record):
    if phase != "Action" or record.get("finish") != "stop":
        return raw
    line = raw.strip()
    match = re.fullmatch(r"(?:Action \d+:[ \t]*)?Finish\[([^\[\]\r\n]+)", line)
    if match and match[1].strip() and len(line.splitlines()) == 1:
        record["format_repair"] = "missing_final_bracket"
        return line + "]"
    return raw


SLOT = re.compile(r"(?:^|\n)(Plan|Thought|Action) (\d+):\s*\Z")
HEADER = re.compile(r"^(Plan|Thought|Action|Observation)\s+(\d+):\s*", re.IGNORECASE)
CALL = re.compile(r"\w+\[(?:[^\[\]\n]|\w+\[[^\[\]\n]*\])+\]")


def instruction(role, phase):
    if role == "judge":
        return "End the explanation with exactly one line: Judgment: [Yes] or Judgment: [No]."
    if role == "reflect":
        return "Return only the requested reflection."
    rule = (
        "Complete only the current " + phase + " field. Return its body on one line. "
        "Do not repeat the label, transcript, or other fields. Never simulate an observation. "
    )
    if phase == "Action":
        return rule + (
            "Output only a graph call, comma-separated graph calls, or Finish[answer]. "
            "Use the given function names and bracket syntax. Inside Finish only: " + qwen.RULE
        )
    return rule + "Return a brief " + phase.lower() + " in prose, not an action."


def parse(text, role, slot):
    text = text.strip()
    if not text:
        raise ValueError("Empty content")
    if role == "judge":
        return qwen.judgment(text)
    if role == "reflect":
        return text
    phase, _ = slot
    line = text.splitlines()[0].strip()
    header = HEADER.match(line)
    if header:
        if (header[1].title(), header[2]) != slot:
            raise ValueError("Wrong field or step")
        line = line[header.end() :].strip()
    if not line:
        raise ValueError("Missing field body")
    if phase == "Action":
        # Only validate framing. Tool names, arguments and execution stay with the author.
        if line.startswith("Finish["):
            if not re.fullmatch(r"Finish\[[^\[\]\n]+\]", line) or not line[7:-1].strip():
                raise ValueError("Invalid Finish envelope")
        elif not re.fullmatch(CALL.pattern + r"(?:,\s*" + CALL.pattern + r")*", line):
            raise ValueError("Expected one action line")
    elif CALL.match(line):
        raise ValueError("Unexpected action in prose field")
    return line


def generate(url, messages, record, field):
    data = {
        "model": qwen.MODEL,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "seed": record["seed"],
        "reasoning_effort": "high",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if field:
        schema = {
            "type": "object",
            "properties": {field: {"type": "string"}},
            "required": [field],
            "additionalProperties": False,
        }
        data["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "completion", "schema": schema, "strict": True},
        }
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as stream:
        text = read_stream(stream, record, prose=not field)
    if field:
        obj = json.loads(text)
        if not isinstance(obj, dict) or set(obj) != {field} or not isinstance(obj[field], str):
            raise ValueError("Invalid completion envelope")
        text = obj[field]
    return text


class Chat(qwen.Chat):
    def complete(self, role, system, prompt, temp, top_p):
        slot = SLOT.search(prompt) if role == "agent" else None
        if role == "agent" and not slot:
            raise ValueError("Author prompt missing terminal field")
        slot = slot.groups() if slot else (role, "")
        phase = slot[0]
        rule = instruction(role, phase)
        attempts = []
        call = {
            "role": role,
            "phase": phase,
            "step": slot[1],
            "attempts": attempts,
            "temperature": 0,
            "top_p": 1,
            "seed": 17,
        }
        qwen.local.calls.append(call)
        for attempt in range(2):
            rec = {"seed": 17 + attempt}
            attempts.append(rec)
            field = phase.lower() if attempt else None
            suffix = rule
            if field:
                suffix += (
                    " The prior response could not be parsed. Return a JSON object with "
                    "one string field named " + field + " containing the requested body."
                )
            messages = [
                {"role": "system", "content": system + "\n" + suffix},
                {"role": "user", "content": prompt},
            ]
            try:
                raw = generate(self.url, messages, rec, field)
                rec["raw_text"] = raw
                value = parse(close_finish(raw, phase, rec), role, slot)
            except ValueError as exc:
                rec["error"] = str(exc)[:160]
                if attempt:
                    raise
                continue
            call.update(
                text=value,
                usage=rec.get("usage"),
                reasoning_chars=rec.get("reasoning_chars"),
                seed=rec["seed"],
            )
            return value
