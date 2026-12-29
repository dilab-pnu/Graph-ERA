import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "extraction")]

import extract
from m3d_extractor.agents.interlayer_dielectric_validation_agent import InterlayerDielectricValidationAgent
from m3d_extractor.agents.transistor_agent import _is_aggregate_transistor_label


class ReleaseTests(unittest.TestCase):
    def test_frozen_inputs(self):
        manifest = json.loads((ROOT / "tests/source-hashes.json").read_text(encoding="utf-8"))
        for name, expected in manifest.items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)

    def test_extraction_command(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs = Path(temp)
            (inputs / "paper_001.pdf").touch()
            args = ["extract.py", "--pdf-dir", temp, "--output", str(inputs / "out"), "--served-model", "local"]
            with patch.object(sys, "argv", args), patch.object(extract.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(extract.main(), 0)
            command = run.call_args.args[0]
            self.assertEqual(Path(command[1]), ROOT / "extraction/run_extraction.py")
            self.assertTrue(Path(command[1]).is_file())
            self.assertEqual(command[command.index("--max-new-tokens") + 1], "16384")
            self.assertEqual(run.call_args.kwargs["env"]["M3D_VLLM_JSON_OBJECT"], "1")

    def test_extractor_device_labels(self):
        self.assertFalse(_is_aggregate_transistor_label("top nFET"))
        self.assertTrue(_is_aggregate_transistor_label("CMOS inverter"))

    def test_ild_decision_routes_candidate_records(self):
        films = [{"ild_label": "gate oxide", "material": "HfO2", "thickness": "50 nm"},
                 {"ild_label": "separator", "material": "SiO2", "thickness": "90 nm"}]

        class RecordedDecision:
            def generate_json(self, prompt):
                assert "HfO2" in prompt and "SiO2" in prompt
                return {"interlayer_dielectric": [{"candidate_index": "2"}],
                        "rejected_interlayer_dielectric": [{"candidate_row": films[0]}]}

        with tempfile.TemporaryDirectory() as temp:
            paper = Path(temp) / "paper_test"
            paper.mkdir()
            (paper / "cleaned_full.md").write_text("The SiO2 separator lies between tiers. HfO2 is the gate oxide.")
            agent = InterlayerDielectricValidationAgent(RecordedDecision())
            result = agent.run(paper, candidate_rows=films)
            self.assertEqual([r["material"] for r in result.interlayer_dielectric_rows], ["SiO2"])
            self.assertEqual([r["material"] for r in result.rejected_interlayer_dielectric_rows], ["HfO2"])

if __name__ == "__main__":
    unittest.main()
