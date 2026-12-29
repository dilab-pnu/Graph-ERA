"""Load controller code from pinned, local Git objects. No changes to the checkout."""

import ast
import importlib
import re
import subprocess
import sys
from pathlib import Path

REPOS = {
    "cot": ("faea29f7a42e32522d0262757729ac66169273fb", "Graph-CoT/code", "GraphAgent"),
    "counselor": (
        "114b24ef2f5add4b32428c5c755d86bce7456497",
        "Graph-Counselor/code",
        "GraphAgent_Plan_Reflect_vllm",
    ),
}


def compatible(name, source):
    text = source.decode("utf8").replace("\r\n", "\n")
    # Omit unused notebook, cloud and older HF integration imports.
    text = re.sub(
        r"^(?:from (?:IPython|langchain_community.chat_models|transformers) import .*|import (?:qianfan|torch|tiktoken|openai|pandas as pd))$",
        "",
        text,
        flags=re.MULTILINE,
    )
    text = text.replace("from langchain.prompts import", "from langchain_core.prompts import")
    if name.startswith("GraphAgent"):
        start = text.index("        if args.llm_version in")
        end = text.index(
            "        self.graph_definition ="
            if name == "GraphAgent.py"
            else "        self.reflexion_strategy =",
            start,
        )
        text = (
            text[:start]
            + "        self.enc = self.enc2 = args.encoder\n        self.llm = args.chat\n\n"
            + text[end:]
        )
        if name == "GraphAgent.py":
            text = text.replace(
                "if self.llm_version in ['gpt-3.5-turbo',",
                "if self.llm_version in ['Qwen4-35B-A3B-NVFP4', 'gpt-3.5-turbo',",
            )
        else:
            text = text.replace(
                'elif self.llm_version in ["../model/Qwen2.5-72B-Instruct",',
                'elif self.llm_version in ["Qwen4-35B-A3B-NVFP4", "../model/Qwen2.5-72B-Instruct",',
            )
            text = text.replace(
                'elif self.reflect_version in ["Qwen2.5-72B-Instruct"]:',
                'elif self.reflect_version in ["Qwen4-35B-A3B-NVFP4", "Qwen2.5-72B-Instruct"]:',
            )
            text = text.replace('"model": "Qwen2.5-72B-Instruct"', '"model": self.llm_version')
        text = "from ast import literal_eval as eval\n" + text

    def methods(src):
        return {
            a.name: ast.dump(a) for a in ast.walk(ast.parse(src)) if isinstance(a, ast.FunctionDef)
        }

    old, new = methods(source), methods(text)
    changes = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    allowed = (
        {"__init__", "prompt_agent", "prompt_reflection"}
        if name.startswith("GraphAgent")
        else set()
    )
    if changes - allowed:
        raise ValueError((name, changes))
    return text


def load(method, checkout, dest):
    """Use one comparison method per Python process; import only the selected modules."""
    if any(k in sys.modules for k in ("tools", "graph_prompts", "graph_fewshots")):
        raise RuntimeError("Run one controller per fresh Python process")
    revision, root, controller = REPOS[method]
    (dest / "tools").mkdir()
    (dest / "tools" / "__init__.py").touch()
    (dest / "tools" / "retriever.py").touch()
    for name in (
        controller + ".py",
        "tools/graph_funcs.py",
        "graph_fewshots.py",
        "graph_prompts.py",
    ):
        data = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{revision}:{root}/{name}"]
        )
        (dest / name).write_text(compatible(name, data), encoding="utf8")
    sys.path.insert(0, str(dest.resolve()))
    try:
        mod = importlib.import_module(controller)
        prompts = importlib.import_module("graph_prompts")
        retriever = importlib.import_module("tools.retriever")
    finally:
        sys.path.pop(0)
    if Path(mod.__file__).resolve().parent != dest.resolve():
        raise RuntimeError("Unexpected controller import")
    # The study removed the two cutoffs, not the Finish or reflection decisions.
    getattr(mod, controller).is_halted = lambda self: False
    return mod, prompts, retriever
