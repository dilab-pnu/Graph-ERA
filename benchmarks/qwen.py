"""Local chat transport for the two author-provided completion interfaces."""

import json
import re
import threading
import urllib.request
from types import SimpleNamespace

from graph_era.runtime import MODEL

RULE = "Give only the requested answer. Address all requested parts including units, conditions, reasons or proposals where requested. Do not give internal IDs. Keep the entire answer on one line inside Finish, without nested square brackets."
local = threading.local()


def judgment(text):
    """Map one explicit final verdict to the author's case-sensitive wire format."""
    # The author prompt also permits an isolated [yes] or [no]. Never infer a
    # verdict from an explanation, or let a parse failure default to approval.
    cleaned = re.sub(r"(?<!\w)[*_`]+|[*_`]+(?!\w)", "", text).strip()
    markers = re.findall(r"(?i)\[\s*(yes|no)\s*\]", cleaned)
    match = re.search(
        r"(?im)(?:\bjudge?ment\s*:\s*|^[ \t]*)\[\s*(yes|no)\s*\]\s*\.?\s*\Z",
        cleaned,
    )
    if not match or len(markers) != 1:
        raise ValueError("Missing or ambiguous Graph Counselor judgment")
    return f"Judgment: [{match[1].title()}]"


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as resp:
        return resp.read().decode()


def generate(url, messages, temperature, top_p, seed):
    data = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "reasoning_effort": "high",
        "stream": False,
    }
    response = json.loads(request(url + "/v1/chat/completions", data))
    choice = response["choices"][0]
    msg = choice["message"]
    if choice["finish_reason"] != "stop" or not (msg.get("content") or "").strip():
        raise RuntimeError("No complete answer from vLLM: " + str(choice["finish_reason"]))
    return (
        msg["content"].strip(),
        response["usage"],
        len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
    )


class Chat:
    def __init__(self, url):
        self.url = url

    def complete(self, role, system, prompt, temp, top_p):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        seed = 17 + len(local.calls)
        text, usage, reasoning = generate(self.url, messages, temp, top_p, seed)
        if role == "agent":
            # The author's completion ends at newline. Apply it to content, never to Qwen reasoning.
            label = re.search(r"(?:^|\n)((?:Action|Thought|Plan) \d+:)\s*$", prompt)
            if label:
                text = text.removeprefix(label[1]).lstrip()
            text = text.split("\n", 1)[0].strip()
        call = {
            "role": role,
            "text": text,
            "usage": usage,
            "reasoning_chars": reasoning,
            "temperature": temp,
            "top_p": top_p,
            "seed": seed,
        }
        local.calls.append(call)
        if role == "judge":
            call["raw_text"] = text
            call["text"] = judgment(text)
        return call["text"]

    def __call__(self, messages):
        return SimpleNamespace(
            content=self.complete("agent", messages[0].content, messages[1].content, 0, 1)
        )

    def post(self, role, json):
        if role not in {"agent", "judge", "reflect"} or json["model"] != MODEL:
            raise ValueError("Unexpected original model route")
        result = self.complete(
            role, "You are a helpful AI bot.", json["prompt"], json["temperature"], json["top_p"]
        )
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"text": result}]})
