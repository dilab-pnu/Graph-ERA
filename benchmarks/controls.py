"""Run the original action loops with the project encoder and M3D data adapter."""

import copy
import json
import sqlite3
import threading
from types import SimpleNamespace

import numpy as np

from . import qwen, wire


def bind(method, url, path, encoder, modules, *, tokenizer, schema=None, table=None, folder=None):
    """Use the same graph tools and controller; retrieve top-one nodes via Nemotron."""
    import faiss

    mod, prompts, retriever = modules
    if schema:
        prompts.GRAPH_DEFINITION["m3d"] = schema

    class NodeIndex:
        def __init__(self, args, graph):
            self.graph = graph
            if schema:
                ids, vectors = table
                types = {nid: name for name, rows in graph.items() for nid in rows}
                keep = [j for j, i in enumerate(ids) if str(i) in types]
                self.lookup = [(types[str(ids[j])], str(ids[j])) for j in keep]
                self.index = faiss.IndexFlatIP(vectors.shape[1])
                self.index.add(np.ascontiguousarray(vectors[keep]))
                if len(types) != len(self.lookup):
                    raise ValueError("Mismatched KG index")
            else:
                self.matrix = np.load(folder / "nodes.npy", mmap_mode="r", allow_pickle=False)
                self.db = sqlite3.connect(
                    (folder / "graph.db").resolve().as_uri() + "?mode=ro",
                    uri=True,
                    check_same_thread=False,
                )
                if sum(map(len, graph.values())) != len(self.matrix):
                    raise ValueError("Mismatched MAG index")

        def search_single(self, query, topk=1):
            vector = encoder.encode([query], query=True)
            if schema:
                _, indices = self.index.search(vector, topk)
                group, nid = self.lookup[int(indices[0, 0])]
            else:
                _, indices = faiss.knn(vector, self.matrix, topk, metric=faiss.METRIC_INNER_PRODUCT)
                kind, nid = self.db.execute(
                    "SELECT kind,original FROM nodes WHERE i=?", (int(indices[0, 0]) + 1,)
                ).fetchone()
                group = kind + "_nodes"
            return nid, self.graph[group][nid]

    retriever.Retriever = NodeIndex
    chat = wire.Chat(url) if schema else qwen.Chat(url)
    args = SimpleNamespace(
        encoder=tokenizer,
        chat=chat,
        llm_version=qwen.MODEL,
        dataset="m3d" if schema else "maple",
        ref_dataset="maple",
        max_steps=None,  # Both study runs disable is_halted; Finish still ends a round.
        graph_dir=str(path),
        judge_correct="llm",
        max_reflect=2,
        eval_llm_version=qwen.MODEL,
        reflect_version=qwen.MODEL,
        reflexion_strategy="Reflexion",
        reflect_prompt="multiple",
        compound_strategy="plan_compound",
        api_url="agent",
        api_url2="judge",
        api_url3="reflect",
    )
    if method == "cot":
        agent = mod.GraphAgent(args, prompts.graph_agent_prompt)
    else:
        assert method == "counselor"
        mod.requests = chat
        agent = mod.GraphAgent_Plan_Reflect_vllm(
            args,
            prompts.reflect_graph_compound_and_plan_prompt,
            prompts.graph_compound_and_plan_reflect_prompt,
            prompts.graph_compound_and_plan_eval_prompt,
            prompts.graph_compound_and_plan_reflect_prompt_base,
            prompts.graph_compound_and_plan_reflect_prompt_short_multiple,
        )

    return agent


class Observe:
    def __init__(self, obj, search=False):
        self.obj = obj
        self.lock = threading.Lock() if search else None

    def __getattr__(self, name):
        fn = getattr(self.obj, name)
        if name != "search_single" and not name.startswith("check_"):
            return fn

        def invoke(*args, **kwargs):
            try:
                if self.lock:
                    with self.lock:
                        value = fn(*args, **kwargs)
                else:
                    value = fn(*args, **kwargs)
            except Exception as exc:
                qwen.local.tools.append({"name": name, "args": args, "error": repr(exc)})
                raise
            qwen.local.tools.append(
                {"name": name, "args": args, "value": value[0] if self.lock else value}
            )
            return value

        return invoke


def instrument(agent):
    agent.node_retriever = Observe(agent.node_retriever, search=True)
    agent.graph_funcs = Observe(agent.graph_funcs)


def trial(template, question, journal):
    agent = copy.copy(template)
    agent.idd, agent.reflections = [], []
    qwen.local.calls, qwen.local.tools = [], []
    try:
        agent.run(question, "")
        answer = str(agent.answer) if agent.finished and agent.answer is not None else ""
        if not answer.strip():
            answer = ""
        return {
            "status": "answered" if answer.strip() else "unresolved",
            "model_answer": answer,
            "calls": len(qwen.local.calls),
            "rounds": getattr(agent, "round_n", 1),
            "actions": [t["name"] for t in qwen.local.tools if "error" not in t],
            "tool_errors": sum("error" in t for t in qwen.local.tools),
            "judgments": sum(c["role"] == "judge" for c in qwen.local.calls),
        }
    finally:
        with journal.open("x", encoding="utf8") as f:
            json.dump(
                {
                    "question": question,
                    "tools": qwen.local.tools,
                    "generations": qwen.local.calls,
                    "scratchpad": agent.scratchpad,
                },
                f,
                ensure_ascii=False,
            )
