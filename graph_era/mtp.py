"""Opt-in Qwen 4 MTP profile and vLLM counters; no model or sampling changes."""
from collections import Counter
import json


def enable(argv):
    args = list(argv)
    if "--speculative-config" in args or "--enforce-eager" in args:
        raise ValueError("Expected the unmodified non-speculative vLLM command")
    workers = int(args[args.index("--max-num-seqs") + 1])
    pos = args.index("--compilation-config") + 1
    cfg = json.loads(args[pos])
    if (args[args.index("--served-model-name") + 1] != "Qwen4-35B-A3B-NVFP4"
            or workers != 6 or cfg["cudagraph_mode"] != "FULL_DECODE_ONLY"
            or cfg["cudagraph_capture_sizes"] != list(range(1, workers + 1))):
        raise ValueError("Unexpected study profile")
    # The pinned vLLM build takes token sizes, not request counts, in this option.
    # Preserve 1..6 for the drafter, and 2..12 in steps of 2 for target verification.
    cfg["cudagraph_capture_sizes"] = sorted({i * width for i in range(1, workers+1)
                                             for width in (1, 2)})
    args[pos] = json.dumps(cfg)
    return args + ["--speculative-config", json.dumps(dict(method="mtp", num_speculative_tokens=1))]


def counters(text):
    names = {"vllm:spec_decode_num_drafts": "drafts",
             "vllm:spec_decode_num_draft_tokens": "proposed",
             "vllm:spec_decode_num_accepted_tokens": "accepted",
             "vllm:generation_tokens": "tokens"}
    values = Counter()
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line.split("{", 1)[0].split()[0].removesuffix("_total")
        if name in names:
            values[names[name]] += int(float(line.split()[-1]))
    return values


def validate(stats, enabled):
    proposed, accepted = stats.get("proposed", 0), stats.get("accepted", 0)
    if enabled and not 0 < accepted <= proposed:
        raise RuntimeError("No verified MTP acceptance; do not claim MTP speed")
    if not enabled and (proposed or accepted):
        raise RuntimeError("Baseline unexpectedly used speculative decoding")
