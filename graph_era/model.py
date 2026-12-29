"""Loopback vLLM; structured decisions and native-text synthesis share one transport."""

import json
import os
import re
import time
import urllib.request
from urllib.parse import urlparse
from jsonschema import Draft202012Validator

from .generation import RepeatedOutput, read_stream
from .graph import key


def schema(props):
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


def choice(keys):
    return {"type": "string", "enum": list(keys)}


TEXT = {"type": "string"}


class LocalModel:
    def __init__(self, url, model, seed=17, high=False):
        u = urlparse(url)
        if (
            u.scheme != "http"
            or u.hostname not in ("localhost", "127.0.0.1", "::1")
            or u.username
        ):
            raise ValueError(
                "Local endpoints only; use a loopback tunnel for remote inference"
            )
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.seed = model, seed
        self.trace = []
        self.high = high
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.notify = lambda *args: None
        self.exhausted_requests = set()

    def call(self, role, instruction, payload, response_schema, validate):
        for attempt in range(2):
            data = {
                "model": self.model,
                "temperature": 0,
                "seed": self.seed + attempt,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [
                    {"role": "system", "content": instruction},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
            }
            if response_schema is not None:
                data["response_format"] = dict(
                    type="json_schema",
                    json_schema=dict(name=role, schema=response_schema, strict=True),
                )
            if self.high:
                data["reasoning_effort"] = "high"
            record = {
                "role": role,
                "input_digest": key(data),
                "attempt": attempt + 1,
                "context_ids": sorted(
                    set(re.findall(r"\b[EGHPBDTSC]\d+\b", json.dumps(payload)))
                ),
            }
            if attempt == 0:
                original = record["input_digest"]
                if original in self.exhausted_requests:
                    raise ValueError(
                        "Identical request already failed both attempts. Change evidence or tool."
                    )
            self.trace.append(record)
            self.notify("attempt", dict(record))
            if os.getenv("GRAPH_ERA_PROGRESS") == "1":
                print(f"[{len(self.trace)}] {role}, attempt {attempt+1}", flush=True)
            request = urllib.request.Request(
                self.url,
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            )
            started = time.monotonic()
            try:
                with self.client.open(request, timeout=None) as response:
                    output = read_stream(
                        response, record, prose=response_schema is None
                    )
                if response_schema is None:
                    if not output.strip():
                        raise ValueError("Empty answer")
                    record["output"] = output
                    return validate(output)
                obj = json.loads(output)
                if not isinstance(obj, dict) or set(obj) != set(
                    response_schema["properties"]
                ):
                    raise ValueError("invalid keys")
                err = next(Draft202012Validator(response_schema).iter_errors(obj), None)
                if err:
                    raise ValueError(
                        f"Invalid response at {err.json_path}: {err.validator}"
                    )
                record["output"] = obj
                value = validate(obj)
                return value
            except RepeatedOutput as exc:
                record["error"] = str(exc)
                instruction += (
                    " Your previous output repeated without progress. Reconsider from evidence. "
                    "State each requested fact only once and stop; omit all commentary."
                    if response_schema is None
                    else " A previous generation repeated. Select one valid decision with no duplicate entries."
                )
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                record["error"] = str(exc)[:250]
                payload = {"original": payload, "correction_required": record["error"]}
            except (OSError, RuntimeError) as exc:
                record["error"] = type(exc).__name__ + ": " + str(exc)[:200]
                raise
            finally:
                record["elapsed_s"] = round(time.monotonic() - started, 3)
                self.notify("response", dict(record))
        self.exhausted_requests.add(original)
        raise ValueError(f"{role} failed twice: {self.trace[-1]['error']}")

    def choose(self, role, instruction, context, options):
        return self.call(
            role,
            instruction,
            dict(context=context, options=options),
            schema({"id": choice(options)}),
            lambda row: row["id"],
        )
