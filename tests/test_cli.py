from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from graph_era import Graph, ask, cli
from test_agent import Hits, Script, finish, plan
from test_graph import Fixture


class Launcher(Fixture):
    def test_build_example(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "coatings.json"
        db = self.root / "coatings.sqlite"
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(cli.main(["build", str(source), str(db)]), 0)
        with closing(Graph(db)) as graph:
            self.assertEqual(stdout.getvalue().strip(), graph.version)
            edges = graph.steps("n:film", "APPLIED_TO", "in")
            self.assertEqual({(graph[r]["label"], graph[r]["props"]["temperature_C"])
                              for r, _ in edges}, {("Deposition", 90), ("Annealing", 210)})

    def test_ask_dispatch(self):
        with patch.object(cli, "run", return_value=0) as run:
            code = cli.main(["ask", "--db", "study.sqlite", "--index", "index",
                             "--checkpoint", "encoder", "--question", "Test?",
                             "--served-model", "local", "--output", "results"])
        self.assertEqual(code, 0)
        args, = run.call_args.args
        self.assertEqual(ask.inputs(args), ["Test?"])
        self.assertEqual(args.served_model, "local")
        self.assertEqual(args.workers, 6)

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
