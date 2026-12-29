import json
from types import SimpleNamespace
from unittest.mock import patch

import ask
from test_agent import Hits, Script, finish, plan
from test_graph import Fixture


class Launcher(Fixture):
    def test_prompts_only(self):
        p = self.root / "input.json"
        args = SimpleNamespace(question=None, questions=p)
        for data in [[], ["  "], [{"question": "test", "answer": "leak"}]]:
            p.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                ask.inputs(args)
        p.write_text('["A", "B"]', encoding="utf8")
        self.assertEqual(ask.inputs(args), ["A", "B"])

    def test_mtp_profile(self):
        command = ask.mtp.enable(ask.command("weights", 8000))
        cfg = json.loads(command[command.index("--speculative-config") + 1])
        self.assertEqual(cfg, {"method":"mtp", "num_speculative_tokens":1})
        self.assertNotIn("--enforce-eager", command)

    def test_investigation_and_replay(self):
        hits = Hits()
        hits.refs = ["n:a"]
        model = Script([
            plan("walk", ["flow", "trend"], ref="n:a", relation="serves",
                 side="in", **{"return":"nodes"}),
            finish(["S2"], []),
            dict(items=[dict(text="Flow: 1.25.", refs=["n:y"]),
                        dict(text="No trend established.", refs=["S2"])])
        ])
        with patch.object(ask, "LocalModel", return_value=model):
            status = ask.investigate(1, "user request", self.g, hits,
                                     "http://127.0.0.1:8000/v1", "test", self.root, None)
        self.assertEqual(status, "answered")
        out = json.loads((self.root / "0001.json").read_bytes())
        self.assertIn("e:h", out["sources"])
        self.assertTrue((self.root / "0001.jsonl").is_file())
