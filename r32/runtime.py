"""Private vLLM serving and concurrent-decode gate for new research runs."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
import urllib.request
from .model import LocalModel
from .graph import Graph, require, dump

WORKERS = 6
MODEL = "Qwen4-35B-A3B-NVFP4"
CONFIG = dict(
    mode=0,
    cudagraph_mode="FULL_DECODE_ONLY",
    cudagraph_capture_sizes=list(range(1, WORKERS + 1)),
)


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        f.write(dump(data))


def command(weights, port):
    return [
        "vllm",
        "serve",
        str(weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        MODEL,
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--seed",
        "17",
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.73",
        "--max-num-seqs",
        str(WORKERS),
        "--compilation-config",
        json.dumps(CONFIG),
        "--reasoning-parser",
        "qwen4",
        "--generation-config",
        "vllm",
    ]


def metrics(text):
    values = Counter()
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0].split()[0]
        if name == "vllm:num_requests_running":
            values["running"] += float(line.split()[-1])
        elif name in (
            "vllm:cudagraph_step_tokens_count",
            "vllm:cudagraph_step_tokens_sum",
        ):
            labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
            if labels.get("batch", "").lower() == "decode" and (
                labels.get("runtime_mode", "").split(".")[-1].upper() == "FULL"
            ):
                values[name.rsplit("_", 1)[-1]] += float(line.split()[-1])
    return values


def scrape(url):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(url + "/metrics", timeout=10) as resp:
        return resp.read().decode()


def verification(url, model, out, db, search):
    from .model import LocalModel

    def probe(n):
        # Six distinct structured requests; no research questions or saved responses.
        llm = LocalModel(url + "/v1", model, seed=17, high=True)
        opts = list("ABCDEF")
        context = {s: [9 if j == n else 1, 2] for j, s in enumerate(opts)}
        answer = llm.choose(
            "check", "Choose the identifier with the largest sum.", context, opts
        )
        record = llm.trace[-1]
        require(
            answer == opts[n] and record.get("usage") and record.get("reasoning_chars"),
            ("Probe failed", n, answer),
        )
        return dict(
            answer=answer,
            calls=len(llm.trace),
            seconds=record["elapsed_s"],
            usage=record["usage"],
            digest=record["input_digest"],
        )

    def search_probe(n):
        graph = Graph(db)
        try:
            results = search(graph, "retrieval probe " + str(n))
            require(results, "No dense retrieval")
            return next(iter(results))
        finally:
            graph.close()

    before = metrics(scrape(url))
    samples = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        retrieval = list(pool.map(search_probe, range(WORKERS)))
        started = time.monotonic()
        pending = [pool.submit(probe, n) for n in range(WORKERS)]
        while not all(f.done() for f in pending):
            samples.append(metrics(scrape(url)))
            time.sleep(0.25)
        probes = [f.result() for f in pending]
        elapsed = time.monotonic() - started
    for _ in range(10):
        text = scrape(url)
        after = metrics(text)
        samples.append(after)
        steps = after["count"] - before["count"]
        tokens = after["sum"] - before["sum"]
        if tokens > steps > 0:
            break
        time.sleep(0.5)
    peak = max(s["running"] for s in samples)
    (out / "probe_metrics.txt").write_text(
        "\n".join(
            l
            for l in text.splitlines()
            if l.startswith(("vllm:cudagraph", "vllm:num_requests_running"))
        )
    )
    stats = dict(
        probes=probes,
        retrieval=retrieval,
        seconds=elapsed,
        peak_running=peak,
        full_decode_steps=steps,
        full_decode_tokens=tokens,
        mean_unpadded_batch=tokens / steps if steps else 0,
    )
    save(out / "parallel_probe.json", stats)
    print(
        "GRAPH PROBE",
        {k: v for k, v in stats.items() if k not in ("probes", "retrieval")},
        flush=True,
    )
    require(len({p["digest"] for p in probes}) == WORKERS, "Probe collision")
    # More *unpadded* tokens than forward passes proves multi-request decoding.
    require(tokens > steps > 0, "No concurrent full CUDA graph decoding measured")
