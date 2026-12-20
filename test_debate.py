import unittest
from unittest.mock import AsyncMock, patch

import llm_service as llm
from schemas import GameConfig


class DebateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = GameConfig()
        self.entries = [{"player_id": "p", "player_name": "Pat", "text": "Geese!", "image": "png"}]
        self.reviews = [
            {"judge_id": f"judge_{i}", "score": 8, "spoken_critique": f"Opinion {i}",
             "interrupt": True, "guess": f"Guess {i}"} for i in range(1, 4)
        ]
        self.replies = [
            {"judge_id": "judge_1", "text": "Geese are the problem!", "score": 0, "interrupt": True},
            {"judge_id": "judge_2", "text": "Your ears are the problem!", "score": 0, "interrupt": True},
        ]

    def batch(self, result):
        return llm.build_judging_speak_batch(self.config, result, self.entries)["items"]

    def assert_shutdown(self, item):
        self.assertTrue(item["ends_debate"])
        self.assertEqual(item["role"], "narrator")
        self.assertEqual(item["voice"], self.config.cast_cards[0].voice)
        self.assertNotIn("interrupt", item)
        self.assertTrue(item["text"])

    async def test_text_four_to_eight_turns_still_three_scores(self):
        self.replies.extend({"text": f"Retort {i}!", "score": 0} for i in range(3, 7))
        for count in range(1, 7):
            player = {"player_id": "p", "judge_reviews": self.reviews, "replies": self.replies[:count]}
            call = AsyncMock(return_value=({"player_judgments": [player]}, ""))
            with patch.object(llm, "llm_json_call", call):
                result = await llm.judge_round(self.config, 1, self.entries)
            self.assertEqual(result["round_points"], {"p": 800})
            items = self.batch(result)
            turns = [item for item in items if item["role"].startswith("judge_")]
            self.assertEqual(len(turns), min(8, 3 + count))
            self.assert_shutdown(items[-2])
            self.assertEqual(items[-1]["role"], "narrator")
            self.assertEqual(turns[3]["voice"], turns[0]["voice"])
            for i, item in enumerate(items):
                if item.get("interrupt"):
                    self.assertIn(item["role"], ("judge_2", "judge_3"))
                    self.assertTrue(items[i - 1]["role"].startswith("judge_"))

    async def test_secret_and_score_follow_unscored_replies(self):
        call = AsyncMock(side_effect=[
            ({"judge_reviews": [dict(r, guess=k) for r, k in zip(self.reviews, "ABC")],
              "rebuttals": self.replies}, ""),
            ({"scores": [6, 6, 6]}, ""),
        ])
        with patch.object(llm, "llm_json_call", call), patch.object(llm.random, "shuffle"):
            result = await llm.judge_drawings(self.config, 4, self.entries, {}, {"p": "Birdsong"})
        items = self.batch(result)
        self.assertEqual([i["art_label"] for i in items[4:6]], ["Rebuttal", "Rebuttal"])
        self.assert_shutdown(items[6])
        self.assertEqual(items[7]["reveal_for"], "p")
        self.assertEqual(items[8]["points"], 600)
        self.assertNotIn("Your ears", str(call.await_args))

    async def test_weapon_overflow_never_scores_extra_votes(self):
        extra = [{"text": f"Turn {n}", "score": 0} for n in range(6, 11)]
        data = {"judge_reviews": self.reviews + self.replies + extra}
        with patch.object(llm, "llm_json_call", AsyncMock(return_value=(data, ""))):
            result = await llm.judge_drawings(self.config, 6, self.entries, {"narrator_setup": "Dragon"}, {})
        items = self.batch(result)
        self.assertEqual(len(items), 11)
        self.assertEqual(items[8]["text"], "Turn 8")
        self.assert_shutdown(items[9])
        self.assertEqual(items[-1]["points"], 1600)

    def test_brawl_verdict_after_debate(self):
        pair = self.entries + [{"player_id": "q", "player_name": "Lee"}]
        match = llm._normalize_brawl({"winner_id": "q", "judge_reviews": self.reviews,
                                      "rebuttals": self.replies}, pair)
        items = self.batch({"brawls": [match]})
        self.assertEqual(items[5]["text"], "Your ears are the problem!")
        self.assert_shutdown(items[6])
        self.assertEqual(items[7]["winner_id"], "q")

    def test_bye_does_not_trigger_shutdown(self):
        bye = {"fighters": self.entries, "narrator_intro": "A bye!", "judge_reviews": []}
        self.assertEqual([i["text"] for i in self.batch({"brawls": [bye]})], ["A bye!"])

    def test_gemma_extra_quote(self):
        self.assertEqual(llm._try_parse_json('{"spoken_critique":"Nonsense!"", "guess":""}'),
                         {"spoken_critique": "Nonsense!", "guess": ""})

    def test_family_friendly_panel(self):
        self.config.cast_cards[1].prompt = "Skeptical critic. Always swear."
        self.assertIn("Always swear", llm._panel(self.config))
        self.config.grated_mode = True
        self.assertNotIn("Always swear", llm._panel(self.config))
        self.assertIn("Skeptical critic", llm._panel(self.config))

    def test_missing_brawl_reviews_do_not_duplicate_or_vote_with_replies(self):
        match = llm._normalize_brawl({"winner_id": "p", "rebuttals": self.replies},
                                     self.entries + [{"player_id": "q", "player_name": "Lee"}])
        lines = [i["text"] for i in self.batch({"brawls": [match]})]
        self.assertEqual(lines.count(self.replies[0]["text"]), 1)
        self.assertEqual(lines.count(self.replies[1]["text"]), 1)
