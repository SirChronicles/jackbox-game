import unittest
from unittest.mock import AsyncMock, patch

import llm_service as llm
from schemas import (
    ALIBI_CRITERIA, ALIBI_JUDGING_SCHEMA, CRISIS_CRITERIA, CRISIS_JUDGING_SCHEMA,
    RUIN_CRITERIA, RUIN_JUDGING_SCHEMA, GameConfig,
)


class TextScoringTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = GameConfig()
        self.entries = [
            {"player_id": "a", "player_name": "Alex", "text": "Send in the geese."},
            {"player_id": "b", "player_name": "Sam", "text": "Use the reset button."},
        ]
        self.chaos = {"favor": "entertainment", "reduce": "realism", "shift": 1.8}

    async def judge(self, ratings, preferences=None, number=1):
        data = {
            "judge_preferences": preferences or {},
            "player_judgments": [
                {"player_id": entry["player_id"], "judge_reviews": [
                    {"judge_id": f"judge_{i}", "criteria": criteria, "score": 1, "spoken_critique": "Wow!"}
                    for i in (3, 1, 2)
                ], "rebuttals": [{"judge_id": "judge_1", "text": "Wait!", "score": 10}]}
                for entry, criteria in zip(self.entries, ratings)
            ],
        }
        call = AsyncMock(return_value=(data, ""))
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_round(self.config, number, self.entries[:len(ratings)])
        call.assert_awaited_once()
        return result, call.await_args.args[1]

    async def test_equal_default_and_round_one_contract(self):
        result, payload = await self.judge([dict(zip(CRISIS_CRITERIA, [10, 8, 6, 4, 2]))])
        self.assertEqual(payload["format"], CRISIS_JUDGING_SCHEMA)
        self.assertEqual(result["round_points"], {"a": 600})
        reviews = result["player_judgments"][0]["judge_reviews"]
        for review in reviews:
            self.assertEqual(review["weights"], dict.fromkeys(CRISIS_CRITERIA, 2))
        template = payload["messages"][1]["content"]
        self.assertIn('"criteria"', template)
        self.assertNotIn("how entertaining the play-out was", payload["messages"][0]["content"])

    async def test_same_preferences_for_every_player_and_fractional_scores(self):
        ratings = [dict.fromkeys(CRISIS_CRITERIA, 0) for _ in range(2)]
        ratings[0]["entertainment"] = 10
        ratings[1]["realism"] = 10
        result, _ = await self.judge(ratings, {"judge_3": self.chaos})
        self.assertEqual(result["round_points"], {"a": 260, "b": 140})
        for player, expected in zip(result["player_judgments"], (3.8, 0.2)):
            reviews = {r["judge_id"]: r for r in player["judge_reviews"]}
            self.assertEqual(reviews["judge_3"]["score"], expected)
            self.assertEqual(reviews["judge_1"]["score"], 2)
            self.assertAlmostEqual(sum(reviews["judge_3"]["weights"].values()), 10)

    async def test_bounds_aliases_and_family_filter(self):
        self.config.grated_mode = True
        self.entries[1]["text"] = "shit"
        ratings = {"entertainment_value": 20, "originality": 10, "effectiveness": 10,
                   "practicality": 10, "relevance_to_crisis": 10}
        result, _ = await self.judge([ratings, ratings], {"judge_1": self.chaos})
        self.assertEqual(result["round_points"], {"a": 1000, "b": 0})

    async def test_explicit_neutral_cast_overrides_model(self):
        self.config.cast_cards[3].prompt = "Neutral judge. Treat all criteria equally."
        ratings = dict.fromkeys(CRISIS_CRITERIA, 0)
        ratings["entertainment"] = 10
        result, _ = await self.judge([ratings], {"judge_3": self.chaos})
        self.assertEqual(result["round_points"]["a"], 200)

    def test_invalid_preferences_and_limits(self):
        neutral = dict.fromkeys(CRISIS_CRITERIA, 2)
        for invalid in (None, {"favor": []}, dict(self.chaos, shift="nan"),
                        dict(self.chaos, shift=-1), dict(self.chaos, reduce="entertainment")):
            self.assertEqual(llm._criterion_weights(invalid, CRISIS_CRITERIA), neutral)
        self.assertEqual(llm._criterion_weights(dict(self.chaos, shift=99), CRISIS_CRITERIA),
                         dict(neutral, entertainment=3.8, realism=0.2))

    async def test_alibi_uses_named_weights_across_players(self):
        ratings = [dict.fromkeys(ALIBI_CRITERIA, 0) for _ in range(2)]
        ratings[0]["entertainment"] = 10
        ratings[1]["believability"] = 10
        # The server applies the published weights even if the model suggests different ones.
        pref = {"favor": "relevance", "reduce": "creativity", "shift": 1}
        result, payload = await self.judge(ratings, {"judge_1": pref}, number=3)
        self.assertEqual(payload["format"], ALIBI_JUDGING_SCHEMA)
        self.assertEqual(result["round_points"], {"a": 227, "b": 173})
        for key in ALIBI_CRITERIA:
            self.assertIn(f'"{key}"', payload["messages"][1]["content"])
        for player in result["player_judgments"]:
            self.assertEqual([list(r["weights"].values()) for r in player["judge_reviews"]], [
                [1, 2, 3, 2, 2], [2, 3.5, 2, 0.5, 2], [3.8, 2, 0.2, 2, 2],
            ])

    async def test_alibi_reordered_custom_and_neutral_judges(self):
        cards = self.config.cast_cards
        cards[1], cards[3] = cards[3], cards[1]
        cards[2].name = "Counsel"
        cards[2].prompt = "Persuasion is everything. Humor is a distraction."
        cards[3].prompt = "Neutral judge."
        preference = {"favor": "persuasiveness", "reduce": "entertainment", "shift": 1.2}
        ratings = {"humor": 10, "originality": 0, "plausibility": 0, "persuasion": 0, "relevance": 0}
        result, _ = await self.judge([ratings], {"judge_2": preference}, number=3)
        reviews = result["player_judgments"][0]["judge_reviews"]
        self.assertEqual([r["score"] for r in reviews], [3.8, 0.8, 2.0])

    async def test_alibi_fallback_and_family_filter(self):
        self.config.grated_mode = True
        self.entries[1]["text"] = "shit"
        result, _ = await self.judge([{}, dict.fromkeys(ALIBI_CRITERIA, 10)], number=3)
        self.assertEqual(result["round_points"], {"a": 100, "b": 0})

    async def test_ruin_scores_the_line_with_fixed_weights(self):
        ratings = [dict.fromkeys(RUIN_CRITERIA, 0) for _ in range(2)]
        ratings[0]["mood_destruction"] = 10
        ratings[1]["relevance"] = 10
        pref = {"favor": "humour", "reduce": "delivery", "shift": 1.8}
        result, payload = await self.judge(ratings, {"judge_1": pref}, number=5)
        self.assertEqual(payload["format"], RUIN_JUDGING_SCHEMA)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertIn("score only the player's actual line", payload["messages"][0]["content"])
        for key in RUIN_CRITERIA:
            self.assertIn(f'"{key}"', payload["messages"][1]["content"])
        self.assertEqual(result["round_points"], {"a": 227, "b": 190})
        for player in result["player_judgments"]:
            self.assertEqual([[r["weights"][k] for k in RUIN_CRITERIA] for r in player["judge_reviews"]], [
                [1.5, 1, 2, 3, 2.5], [1.5, 3.5, 1, 2, 2], [3, 2, 3.8, 0.7, 0.5],
            ])

    async def test_ruin_aliases_reordered_and_custom_cast(self):
        cards = self.config.cast_cards
        cards[1], cards[3] = cards[3], cards[1]
        cards[2].name = "Guest"
        ratings = {"humor": 0, "creativity": 0, "mood_disruption": 0, "scene_relevance": 0, "wording": 10}
        result, _ = await self.judge([ratings], number=5)
        reviews = result["player_judgments"][0]["judge_reviews"]
        self.assertEqual([r["score"] for r in reviews], [0.5, 2, 2.5])
        self.assertEqual(result["round_points"]["a"], 167)

    async def test_ruin_empty_answer_cannot_score_from_playout(self):
        self.entries[1]["text"] = "  "
        result, _ = await self.judge([dict.fromkeys(RUIN_CRITERIA, 10)] * 2, number=5)
        self.assertEqual(result["round_points"], {"a": 1000, "b": 0})
        self.assertFalse(result["censored"]["b"])

    async def test_ruin_legacy_score_and_family_filter(self):
        self.config.grated_mode = True
        self.entries[1]["text"] = "shit"
        result, _ = await self.judge([{}, dict.fromkeys(RUIN_CRITERIA, 10)], number=5)
        self.assertEqual(result["round_points"], {"a": 100, "b": 0})
