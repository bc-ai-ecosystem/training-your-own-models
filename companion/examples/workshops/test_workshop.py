"""Replay is the public boundary shared by the book and the project commands."""

import unittest

from audit import score


class Score(unittest.TestCase):
    def test_cannot_hide_last_defect(self):
        gold = {"a": "intact", "b": "chipped", "c": "scratched"}
        answers = {"a": "chipped", "b": "chipped", "c": "intact"}
        result = score("inspection", gold, answers)
        self.assertEqual((result["right"], result["false"], result["miss"]), (1, 1, 1))
        del answers["c"]
        with self.assertRaises(ValueError):
            score("inspection", gold, answers)

    def test_refuse_different_gold_across_trials(self):
        from audit import validate, digest

        a = {"a": "intact"}
        recipe = {"hypothesis": "test", "settings": {}}
        run = dict(
            study="vision",
            split="validation",
            number=1,
            recipe=recipe,
            gold=a,
            cases=digest(a),
            predictions=[dict(seed=s, answers=a) for s in [3, 11]],
        )
        self.assertEqual(
            validate(run, "vision", 1, "validation", recipe, a)[0]["right"], 1
        )
        with self.assertRaises(ValueError):
            validate(run, "vision", 1, "validation", recipe, {"a": "chipped"})

    def test_distillation_reports_paired_wins(self):
        result = score("distill", {"a": 0, "b": 1}, {"a": 1, "b": 1})
        self.assertEqual(result["accuracy"], 0.5)

    def test_forgetting_is_visible(self):
        gold = {"old-1": "ok", "new-1": "A"}
        r = score("language", gold, {"old-1": "A", "new-1": "A"})
        self.assertEqual((r["old"], r["new"]), (0, 1))

    def test_final_uses_the_frozen_weights(self):
        from audit import compare_fits

        a = {"predictions": [{"seed": 3, "weights": "abc"}], "gold": {"a": 1}}
        b = {"predictions": [{"seed": 3, "weights": "xyz"}], "gold": {"b": 1}}
        with self.assertRaises(ValueError):
            compare_fits(a, b)

    def test_inspection_abstains_on_disagreement(self):
        from inspection import decide

        self.assertEqual(decide(["intact", "scratched"], "agree"), "review")
        self.assertEqual(decide(["intact", "intact"], "agree"), "intact")
        self.assertEqual(decide(["intact", "review"], "agree"), "review")

    def test_manual_review_does_not_count_as_a_suggestion(self):
        result = score(
            "routing",
            {"a": "review", "b": "invoice", "c": "access"},
            {"a": "invoice", "b": "invoice", "c": "review"},
        )
        self.assertEqual(
            (result["unsafe"], result["suggested"], result["correct"]), (1, 2, 1)
        )

    def test_courier_job_is_not_delivery(self):
        from suggest import suggest

        self.assertEqual(suggest("Can a courier apply for work?"), "review")
        self.assertEqual(suggest("My parcel never arrived."), "delivery")
        self.assertEqual(suggest("Invoice and password reset"), "review")
        self.assertEqual(suggest(""), "review")

    def test_rescan_uses_a_clear_view_before_passing(self):
        from inspection import decide

        self.assertEqual(decide(["intact", "scratched"], "rescan"), "scratched")
        self.assertEqual(decide(["chipped", "intact"], "rescan"), "chipped")
        self.assertEqual(decide([], "rescan"), "review")

    def test_rank_three_counts_but_four_misses(self):
        gold = {"plain-a": "x", "plain-b": "y"}
        result = score(
            "search", gold, {"plain-a": ["a", "b", "x"], "plain-b": ["c", "d", "e"]}
        )
        self.assertEqual((result["plain3"], result["plain1"]), (1, 0))

    def test_one_known_identifier_or_clarify(self):
        from lookup import identify

        codes = {"P-170", "P-171"}
        self.assertEqual(identify("See p170 or P-170", codes), "P-170")
        self.assertEqual(identify("P-170 and P171", codes), "clarify")
        self.assertEqual(identify("P-199", codes), "clarify")
        self.assertEqual(identify("A pale stripe", codes), "search")
        self.assertEqual(identify("P1700", codes), "search")
        self.assertEqual(identify("P170", codes, False), "search")

    def test_invalid_answer_is_not_an_ordinary_miss(self):
        with self.assertRaises(ValueError):
            score("distill", {"a": 1}, {"a": True})
        with self.assertRaises(ValueError):
            score("routing", {"a": "review"}, {"a": "misc"})
        with self.assertRaises(ValueError):
            score("search", {"plain-1": "B"}, {"plain-1": "ABC"})

    def test_one_round_still_pairs_against_baseline(self):
        import tempfile
        import json
        from pathlib import Path
        from audit import ROOT, audit, digest, filename, load

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "vision").mkdir()
            for number in [1, 4]:
                report = load(
                    filename(ROOT / "records", "vision", number, "validation")
                )
                if number == 4:
                    key = next(iter(report["gold"]))
                    report["gold"][key] = (
                        "intact" if report["gold"][key] != "intact" else "chipped"
                    )
                    report["cases"] = digest(report["gold"])
                filename(root, "vision", number, "validation").write_text(
                    json.dumps(report)
                )
            with self.assertRaises(ValueError):
                audit(root, "vision", [4], "validation")

    def test_replay_and_protect_the_choice(self):
        from walk import walk

        self.assertEqual(
            walk("routing", 12)["rounds"]["12"]["scores"][0]["correct"], 21
        )
        self.assertFalse(walk("distill", final=True)["passed"])
        self.assertTrue(walk("inspection", final=True)["passed"])
        with self.assertRaises(ValueError):
            walk("vision", 2, final=True)

    def test_replication_separates_changed_decisions_from_the_rule(self):
        from audit import ROOT
        from replicate import compare
        from walk import walk

        result = compare("inspection", ROOT / "repeat")
        self.assertGreater(result["changed"], 0)
        self.assertTrue(walk("inspection", final=True, root=ROOT / "repeat")["passed"])
