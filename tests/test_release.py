import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ask import controller_arguments, select_question
from graphrag.budget_client import limited_client_class


def run_in_profile(folder, program, *args):
    env = dict(os.environ, PYTHONPATH=str(folder), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    result = subprocess.run([sys.executable, "-c", program, *map(str, args)], env=env,
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise AssertionError(result.stderr or result.stdout)


class ReleaseTests(unittest.TestCase):
    def test_frozen_inputs(self):
        manifest = json.loads((ROOT / "source-hashes.json").read_text(encoding="utf-8"))
        for name, expected in manifest.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)

    def test_question_selection(self):
        self.assertIn("question", select_question("benchmark", "L1-10", None))
        self.assertIn("shared-gate CMOS inverter", select_question("benchmark", "L3-10", None)["question"])
        self.assertEqual(select_question("planning", None, "Which layer?")["question"], "Which layer?")
        with self.assertRaises(ValueError):
            select_question("benchmark", "absent", None)
        with self.assertRaises(ValueError):
            select_question("planning", None, " ")

    def test_controller_limits(self):
        for profile, actions in (("benchmark", 40), ("planning", 100)):
            settings = json.loads((ROOT / "graphrag" / profile / "settings.json").read_text(encoding="utf-8"))
            args = SimpleNamespace(profile=profile, model=Path("weights/generation"),
                                   embedding_model=Path("weights/embedding"), served_model="local",
                                   url="http://127.0.0.1:8000/v1", output=Path("outputs/test"),
                                   cache=Path(".cache"), trust_remote_code=False)
            flags = controller_arguments(args, {"question_id": "test"}, settings)
            def value(flag):
                return flags[flags.index(flag) + 1]
            self.assertEqual(int(value("--max-controller-steps")), actions)
            self.assertEqual(value("--candidate-display-limit"), "30")
            self.assertEqual(value("--max-seed-nodes"), "20")
            self.assertEqual(value("--seed-fusion"), "normalized_combsum")
            self.assertEqual(value("--seed-retrieval-backend"), "dense_embedding")
            self.assertEqual(Path(value("--kg-release")), ROOT / "graph" / profile)
            self.assertEqual(settings["total_llm_tokens_per_method_question"], 12000000)
            self.assertIn("--log-llm-calls", flags)

    def test_graph_profiles(self):
        def nodes(profile):
            with (ROOT / "graph" / profile / "nodes.csv").open(encoding="utf-8-sig", newline="") as f:
                return {row["node_id"]: row for row in csv.DictReader(f)}
        a, b = nodes("benchmark"), nodes("planning")
        self.assertEqual(a.keys(), b.keys())
        changes = [key for key in a if a[key] != b[key]]
        self.assertEqual(len(changes), 234)
        self.assertTrue(all({k for k in a[n] if a[n][k] != b[n][k]} == {"display_label"} for n in changes))
        for profile in ("benchmark", "planning"):
            run_in_profile(ROOT / "graphrag" / profile, """
from pathlib import Path
import sys
from m3d_agentic_graph import PropertyGraphStore, UnifiedGraphEnvironment
g = PropertyGraphStore(Path(sys.argv[1]), seed_fusion='normalized_combsum', seed_retrieval_backend='bm25')
assert (len(g.nodes), len(g.relationships), len(g.paper_meta)) == (14956, 24556, 393)
e = UnifiedGraphEnvironment(g, 'ring oscillator')
page = e.search(['ring oscillator'])
assert len(page['new_candidates']) == 30
e.select_nodes([page['new_candidates'][0]['node']])
options = e.relation_options()
assert options
e.expand([options[0]['option']])
assert e.pending_paths
""", ROOT / "graph" / profile)

    def test_extractor_device_labels(self):
        for profile in ("benchmark", "corpus"):
            run_in_profile(ROOT / "extraction" / profile, """
from m3d_extractor.agents.transistor_agent import _is_aggregate_transistor_label
assert not _is_aggregate_transistor_label('top nFET')
assert _is_aggregate_transistor_label('CMOS inverter')
""")

    def test_ild_decision_routes_candidate_records(self):
        for profile in ("corpus", "benchmark"):
            run_in_profile(ROOT / "extraction" / profile, """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
if sys.argv[1] == 'corpus':
    from m3d_extractor.agents.ild_judge_agent import ILDJudgeAgent as Judge
else:
    from m3d_extractor.agents.interlayer_dielectric_validation_agent import InterlayerDielectricValidationAgent as Judge
films = [{'ild_label': 'gate oxide', 'material': 'HfO2', 'thickness': '50 nm'},
         {'ild_label': 'separator', 'material': 'SiO2', 'thickness': '90 nm'}]
class RecordedDecision:
    def generate_json(self, prompt):
        assert 'HfO2' in prompt and 'SiO2' in prompt
        return {'interlayer_dielectric': [{'candidate_index': '2'}],
                'rejected_interlayer_dielectric': [{'candidate_row': films[0]}]}
with TemporaryDirectory() as d:
    paper = Path(d) / 'paper_test'
    paper.mkdir()
    (paper / 'cleaned_full.md').write_text('The SiO2 separator lies between tiers. HfO2 is the gate oxide.')
    result = Judge(RecordedDecision()).run(paper, candidate_rows=films)
    assert [r['material'] for r in result.interlayer_dielectric_rows] == ['SiO2']
    assert [r['material'] for r in result.rejected_interlayer_dielectric_rows] == ['HfO2']
""", profile)

    def test_token_accounting(self):
        class Client:
            def __init__(self, log):
                self.log_path, self.call_count = log, 0

            def complete(self, system, user, *, max_tokens, json_mode):
                self.call_count += 1
                usage = {"prompt_tokens": 8, "completion_tokens": max_tokens, "total_tokens": 8 + max_tokens}
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"response": {"usage": usage}}) + "\n")
                return "test response"

        caps = {"input_tokens_per_call": 10, "output_tokens_per_call": 4, "total_llm_tokens_per_method_question": 20}
        limited = limited_client_class(Client, caps, tokenize=lambda *args: {"count": 8, "max_model_len": 64})
        with tempfile.TemporaryDirectory() as temp:
            client = limited(Path(temp) / "llm_calls.jsonl")
            self.assertEqual(client.complete("system", "question", max_tokens=9), "test response")
            self.assertEqual(client.used_tokens, 12)
            with self.assertRaisesRegex(RuntimeError, "budget_exhausted"):
                client.complete("system", "question")
            self.assertEqual(client.call_count, 1)


if __name__ == "__main__":
    unittest.main()
