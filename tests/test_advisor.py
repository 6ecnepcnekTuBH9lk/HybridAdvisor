import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

from agents import Analyst, Coordinator
from journal import Run, load_csv, rank_runs


BASE = Path(__file__).resolve().parents[1]
MAIN = load_csv(BASE / "data/experiments.csv")
CASES = load_csv(BASE / "data/checks.csv")


class WorkflowTests(unittest.TestCase):
    def test_memory_and_gap(self):
        model = Mock(side_effect=["BEST", "GAP"])
        bot = Coordinator(model, Analyst(MAIN))
        question = bot.ask("Какой вес выбрать?")
        self.assertIn("R4 или R5", question)
        self.assertIn("α=0,4", bot.ask("R5"))
        self.assertIn("0,443 - 0,419 = 0,024", bot.ask("Какой отрыв?"))
        self.assertEqual(model.call_count, 2)
        self.assertEqual(bot.history[-1]["before"]["selected"], "R5")

    def test_reset(self):
        bot = Coordinator(lambda q: "BEST", Analyst(MAIN))
        bot.ask("R5")
        bot.ask("/сброс")
        self.assertIn("R4 или R5", bot.ask("Что лучше?"))

    def test_switch(self):
        bot = Coordinator(lambda q: "BEST", Analyst(MAIN))
        bot.ask("R4")
        self.assertIn("0,443", bot.ask("А для R5?"))

    def test_no_guess(self):
        bot = Coordinator(lambda q: "BEST", Analyst(CASES))
        bot.ask("Для R6 или R7?")
        self.assertIn("Ожидается", bot.ask("R9"))
        self.assertIn("Не хватает NDCG@10", bot.ask("Для эксперимента R7."))

    def test_wrong_experiment(self):
        bot = Coordinator(lambda q: "BEST", Analyst(MAIN))
        self.assertIn("Нет записей", bot.ask("R12"))
        self.assertIn("0,415", bot.ask("R4"))

    def test_list(self):
        bot = Coordinator(lambda q: "LIST", Analyst(MAIN))
        self.assertIn("0,419", bot.ask("Строки R5"))

    def test_replay(self):
        log = BASE / "examples/session.json"
        turns = json.loads(log.read_text(encoding="utf-8"))["turns"]
        bot = Coordinator(Mock(side_effect=["BEST", "GAP"]), Analyst(MAIN))
        for turn in turns:
            self.assertEqual(bot.ask(turn["question"]), turn["answer"])
            self.assertEqual(bot.history[-1]["trace"], turn["trace"])

    def test_unsupported(self):
        bot = Coordinator(lambda q: "OTHER", Analyst(MAIN))
        bot.ask("Погода?")
        self.assertIsNone(bot.memory.pending)
        self.assertIsNone(bot.memory.selected)


class ToolTests(unittest.TestCase):
    def test_separate_scopes(self):
        best = rank_runs(CASES, "R1").leaders
        self.assertEqual([r.alpha for r in best], [Decimal("0.7")])

    def test_tie(self):
        result = rank_runs(CASES, "R3")
        self.assertEqual([str(r.alpha) for r in result.leaders], ["0.5", "0.8"])
        self.assertEqual(result.gap, 0)

    def test_missing_metric(self):
        for name in ("R7", "R8"):
            result = rank_runs(CASES, name)
            self.assertIn("NDCG@10", result.problem)
            self.assertFalse(result.leaders)

    def test_unknown_weight(self):
        result = rank_runs(CASES, "R9")
        self.assertIn("0,449", result.problem)
        self.assertIn("Неизвестен", result.problem)

    def test_conflict(self):
        self.assertIn("расходятся", rank_runs(CASES, "R10").problem)

    def test_duplicate_does_not_create_a_second_place(self):
        self.assertIsNone(rank_runs(MAIN[:1] * 2, "R4").gap)

    def test_empty(self):
        self.assertTrue(rank_runs(MAIN, "R0").problem)

    def test_zero(self):
        rows = (Run(1, "R1", Decimal(0), Decimal(0)),)
        self.assertEqual(rank_runs(rows, "R1").leaders, rows)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs.csv"
            path.write_text("experiment,alpha,ndcg10\nr21,0.5,0.0", encoding="utf-8-sig")
            self.assertEqual(load_csv(path)[0].experiment, "R21")
            for bad in ("R1,2,0.5", "R1,NaN,0.2", "R1,0.1,-1", "R2,0.1", "R,0,1"):
                path.write_text("experiment,alpha,ndcg10\n" + bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_csv(path)


if __name__ == "__main__":
    unittest.main()
