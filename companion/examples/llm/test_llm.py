"""Fast checks of the lessons in this folder. No model is downloaded: python -m unittest test_llm"""
import math
import unittest

import catalog
import common
import facts
import updates


class LetterTokenizer:
    """One token per character and a tiny chat template: enough to test masks without a download."""
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **_):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


class Masks(unittest.TestCase):
    def test_only_the_answer_is_a_target(self):
        row = {"source_id": "x", "messages": [{"role": "user", "content": "two missing"}, {"role": "assistant", "content": "2 missing"}]}
        coded = common.encode(row, LetterTokenizer())
        self.assertEqual("".join(chr(t) for t in coded["labels"] if t != common.IGNORE), "2 missing</>")
        self.assertIn("two missing", "".join(chr(t) for t in coded["ids"]))  # still read, just not graded

    def test_every_token_of_plain_text_is_a_target(self):
        coded = common.encode({"source_id": "x", "text": "abc"}, LetterTokenizer())
        self.assertEqual(coded["ids"], coded["labels"])

    def test_padding_is_ignored_even_when_it_looks_like_a_real_token(self):
        ids, labels, mask = common.collate([{"ids": [5, 0, 7], "labels": [5, 0, 7]}, {"ids": [5], "labels": [5]}], pad_id=0)
        self.assertEqual(labels.tolist(), [[5, 0, 7], [5, common.IGNORE, common.IGNORE]])
        self.assertEqual(mask.sum().item(), 4)

    def test_too_long_is_an_error_not_a_silent_cut(self):
        with self.assertRaises(ValueError):
            common.encode({"source_id": "x", "text": "a" * 20}, LetterTokenizer(), max_length=10)


class Updates(unittest.TestCase):
    def setUp(self):
        self.rows = {s: updates.make_rows(s, 60, 0) for s in ("train", "valid", "test")}

    def test_no_job_crosses_a_split(self):
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            common.check_splits(self.rows[a], self.rows[b])
        with self.assertRaises(ValueError):
            common.check_splits(self.rows["train"], self.rows["train"][:1])

    def test_right_answers_score_full_marks(self):
        for rows in self.rows.values():
            result = updates.score(rows, [r["messages"][-1]["content"] for r in rows])
            self.assertEqual((result["correct"], result["unsupported"], result["unknown_plan_invented"]), (1, 0, 0))

    def test_exact_fields_catch_swaps_and_changed_actions(self):
        f = next(r["facts"] for r in self.rows["test"] if r["facts"]["status"] == "partly done"
                 and r["facts"]["plan"] != "none")
        note = updates.house_note(f)
        self.assertTrue(updates.check_note(f, note)["exact"])
        for field, changed in [
            ("job", note.replace(f["job"], "Another job")),
            ("plan", note.replace(f["action"], "pick a day")),
            ("result", updates.house_note(f | {"total": f["count"], "count": f["total"]})),
        ]:
            checks = updates.check_note(f, changed)
            self.assertFalse(checks["exact_" + field])
            self.assertFalse(checks["exact"])

    def test_a_fluent_invention_is_caught(self):
        row = next(r for r in self.rows["test"] if r["facts"]["plan"] == "none")
        lie = row["messages"][-1]["content"].replace("not agreed", "Ivo will fix it on Friday")
        checks = updates.check_note(row["facts"], lie)
        self.assertTrue(checks["format"])
        self.assertTrue(checks["unsupported"])
        self.assertFalse(checks["correct"])

    def test_the_lopsided_set_never_shows_an_unknown_plan(self):
        rows = updates.make_rows("train", 60, 0, plans=["dated", "undated"])
        self.assertFalse(any("not agreed" in r["messages"][-1]["content"] for r in rows))


class ToolLoop(unittest.TestCase):
    def play(self, policy, faulty):
        episodes = catalog.make_episodes("test", 80, 0, faulty)
        chats = {id(e): e for e in episodes}
        def answer(batch):
            out = []
            for messages, _ in batch:
                request = next(e["request"] for e in chats.values() if e["messages"][1] is messages[1])
                step = policy(request, messages)
                out.append(step if isinstance(step, str) else f"<tool_call>\n{catalog.json.dumps(step)}\n</tool_call>")
            return out
        return catalog.closed_loop(episodes, answer)

    def test_the_expert_survives_a_live_executor(self):
        self.assertTrue(all(r["end"] == "right" for r in self.play(catalog.expert, faulty=True)))

    def test_timeout_needs_the_retry_and_reason(self):
        episode = next(e for e in catalog.make_episodes("test", 150, 0, True) if e["faults"] == 99)
        messages = episode["messages"]
        self.assertTrue(catalog.matches_timeout(dict(end="right", messages=messages), episode))
        for wrong in (messages[:-3] + messages[-1:], messages[:-1] + [{"content": "I couldn't find it."}]):
            self.assertFalse(catalog.matches_timeout(dict(end="right", messages=wrong), episode))

    def test_perfect_on_recordings_can_still_loop_forever(self):
        def never_gives_up(request, messages):  # identical to the expert on every clean recording
            step = catalog.expert(request, messages)
            last = messages[-1]
            return messages[-2]["tool_calls"][0]["function"] if last["role"] == "tool" and "timeout" in last["content"] else step
        self.assertTrue(all(r["end"] == "right" for r in self.play(never_gives_up, faulty=False)))
        self.assertIn("ran out of turns", {r["end"] for r in self.play(never_gives_up, faulty=True)})

    def test_calls_are_validated_before_anything_runs(self):
        good = '<tool_call>{"name": "lookup_part", "arguments": {"part_id": "P-812"}}</tool_call>'
        self.assertEqual(catalog.parse_call(good)["arguments"]["part_id"], "P-812")
        self.assertIsNone(catalog.parse_call("Which part do you mean?"))
        for bad in (good + good, good.replace("lookup_part", "delete_part"), good.replace("P-812", "812"), good[:-5], good.replace("part_id", "id")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                catalog.parse_call(bad)

    def test_an_invented_count_after_timeouts_is_wrong(self):
        episode = next(e for e in catalog.make_episodes("test", 80, 0, True) if e["faults"] == 99)
        self.assertFalse(catalog.good_answer(episode["request"], 99, "There are 12 in stock, in bin A-3."))


class Preferences(unittest.TestCase):
    def test_the_worked_example_in_the_chapter(self):
        from dpo_small import dpo_loss
        self.assertAlmostEqual(dpo_loss(-12.0, -9.0, -12.0, -9.0), math.log(2), places=6)
        self.assertAlmostEqual(dpo_loss(-10.0, -14.0, -12.0, -9.0), 0.4032, places=4)

    def test_the_reference_matters_not_the_raw_likelihood(self):
        from dpo_small import dpo_loss
        # The chosen answer became LESS likely, but the rejected one fell further, so the loss still improves.
        self.assertLess(dpo_loss(-13.0, -15.0, -12.0, -9.0), math.log(2))


class BlindReview(unittest.TestCase):
    def test_facts_beat_taste_and_sides_are_unshuffled(self):
        import blind_review
        rows = [{"messages": [{"role": "user", "content": str(i)}]} for i in range(20)]
        a, b = [{"text": "true"}] * 20, [{"text": "charming but false"}] * 20
        sheet, key = blind_review.make(rows, a, b, 20, 0)
        self.assertEqual({k["a_side"] for k in key.values()}, {1, 2})
        filled = [dict(zip(blind_review.COLUMNS, map(str, r))) for r in sheet]
        for r in filled:
            false_side = 1 if r["answer_1"].startswith("charming") else 2
            r[blind_review.COLUMNS[4]], r[blind_review.COLUMNS[5]] = ("n", "y") if false_side == 1 else ("y", "n")
            r[blind_review.COLUMNS[6]] = str(false_side)  # the reader liked the false one better
        self.assertEqual(blind_review.score(filled, key)["a_wins"], 20)


class Facts(unittest.TestCase):
    def test_questions_are_not_copied_from_the_pages(self):
        old, new, moved = facts.make_world(0)
        pages = " ".join(r["text"] for r in facts.documents(old, 0, 40))
        self.assertTrue(moved)
        for part in old:
            self.assertIn(old[part], pages)
            self.assertNotIn(facts.bin_question(part), pages)
            self.assertNotIn(facts.room_question(part), pages)


if __name__ == "__main__":
    unittest.main()
