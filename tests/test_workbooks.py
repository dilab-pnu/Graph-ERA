"""Synthetic workbooks only: no manuscript, model or GPU required."""
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("openpyxl"), "install .[study]")
class StudyWorkbooks(unittest.TestCase):
    def setUp(self):
        from openpyxl import Workbook

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.book = Workbook()
        self.addCleanup(self.book.close)
        questions = self.book.create_sheet("M3D questions")
        questions.append(["ID", "Type", "Question", "Reference"])
        responses = self.book.create_sheet("M3D responses")
        responses.append(["ID", "Type", "Method", "Model output", "Correct"])
        for level in ("L1", "L2", "L3", "L4", "H"):
            for i in range(1, 41):
                qid = f"{level}-{i:02d}"
                questions.append([qid, level, f"Ask {qid}", "hidden reference"])
                responses.append([qid, level, "test", "hidden output", 1])
        research = self.book.create_sheet("Research questions")
        research.append(["ID", "Question type", "Record", "Step", "Text"])
        for i in range(1, 21):
            research.append([f"{i:02d}", "test", "Question", None, f"Ask {i}"])
            research.append([f"{i:02d}", "test", "Answer", None, "hidden output"])
        gr = self.book.create_sheet("GR responses")
        gr.append(["ID", "Level", "Method", "Model output", "EM", "ROUGE-L F1"])
        for i in range(140):
            gr.append([i, 1, "test", "hidden output", 1, 1])

    def run_export(self):
        from examples.prepare_study import prepare

        path = self.root / "data.xlsx"
        self.book.save(path)
        with redirect_stdout(StringIO()):
            prepare(path, None, self.root / "export")

    def test_blind_inputs(self):
        self.run_export()
        folder = self.root / "export"
        prompts = json.loads((folder / "m3d.json").read_bytes())
        self.assertEqual(len(prompts), 200)
        self.assertTrue(all(text == f"Ask {qid}" for qid, text in prompts.items()))
        self.assertEqual(json.loads((folder / "m3d-questions.json").read_bytes()),
                         list(prompts.values()))
        self.assertEqual(json.loads((folder / "research-questions.json").read_bytes()),
                         [f"Ask {i}" for i in range(1, 21)])

    def test_unknown_id_despite_correct_count(self):
        self.book["M3D responses"]["A2"] = "L1-99"
        with self.assertRaisesRegex(ValueError, "M3D IDs"):
            self.run_export()
        self.assertFalse((self.root / "export").exists())

    def test_crosswalk(self):
        from examples.prepare_study import link_papers

        crosswalk = self.book.create_sheet("Paper crosswalk")
        crosswalk.append(["Evaluation ID"])
        ids = [f"paper_{i:03d}" for i in range(1, 51)]
        for paper in ids:
            crosswalk.append([paper])
        for name in ("final_multi_agent", "text_only_single_pass"):
            folder = self.root / name
            folder.mkdir()
            (folder / "metadata.csv").write_text("paper_id\n" + "\n".join(reversed(ids)))
        with redirect_stdout(StringIO()):
            link_papers(self.book, self.root)
        crosswalk["A2"] = "paper_999"
        with self.assertRaisesRegex(ValueError, "do not match"):
            link_papers(self.book, self.root)
