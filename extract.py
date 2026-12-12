"""Extract stack, device, circuit, process and performance records from PDFs."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = {
    "corpus": ("run_v5_batch.py", "V5", 12288),
    "benchmark": ("run_extraction.py", "M3D", 16384),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="corpus")
    parser.add_argument("--pdf-dir", type=Path, required=True, help="Directory containing paper_*.pdf.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--omit-thinking-option", action="store_true",
                        help="Omit the chat template thinking flag; use for Mistral Small 3.2.")
    args = parser.parse_args()
    if not any(p.is_file() for p in args.pdf_dir.glob("paper_*.pdf")):
        parser.error("No paper_*.pdf files in the input directory.")
    entry, prefix, limit = PROFILES[args.profile]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update({
        f"{prefix}_VLLM_HTTP_TIMEOUT": "1800", f"{prefix}_VLLM_JSON_OBJECT": "1",
        f"{prefix}_VLLM_DISABLE_THINKING": "0" if args.omit_thinking_option else "1",
        f"{prefix}_RAW_RESPONSE_DIR": str(output / "raw_responses"),
    })
    command = [sys.executable, str(ROOT / "extraction" / args.profile / entry),
               "--pdf-dir", str(args.pdf_dir.resolve()), "--output-dir", str(output),
               "--model", f"vllm:{args.url}|{args.served_model}", "--max-new-tokens", str(limit)]
    return subprocess.run(command, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
