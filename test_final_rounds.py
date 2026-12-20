import json
import unittest
from unittest.mock import AsyncMock, patch

import llm_service as llm
import main
from schemas import (
    ACCURACY_SCHEMA, ARSENAL_CRITERIA, ART_GUESSES_SCHEMA, ART_VISUAL_CRITERIA,
    GameConfig, STANDARD_JUDGING_SCHEMA,
)
from test_brawl import drawing


class FinalRoundsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = GameConfig(round_timer_seconds=61, drawing_timer_seconds=92)
        self.session = main.GameSession("TEST")
        self.entries = [
            {"player_id": "a", "player_name": "Alice", "image": drawing("red")},
            {"player_id": "b", "player_name": "Bob", "image": None},
        ]

    async def test_enabled_rounds_and_timers(self):
        self.assertEqual(main.ACTIVE_ROUND_NUMBERS, list(range(1, 7)))
        self.assertEqual([main.round_seconds(self.cfg, n) for n in range(1, 7)], [61, 92] * 3)
        self.cfg.rounds_enabled = [False, True, False, True, False, True]
        with (patch.object(main, "load_config", return_value=self.cfg),
              patch.object(main, "get_session", return_value=self.session),
              patch.object(main, "_start_round", AsyncMock())):
            await main.start_game_flow("TEST")
            self.assertEqual(self.session.rounds, [2, 4, 6])

    async def test_private_concepts_on_both_updates_and_refresh(self):
        session = self.session
        session.current_round = 4
        session.phase = "prompt"
        session.scenario = await llm.generate_round_scenario(self.cfg, 4)
        with patch.object(llm, "llm_json_call", AsyncMock(return_value=(
                {"ideas": ["Monday in a bottle", "monday in a bottle"]}, ""))):
            session.secret_concepts = await llm.generate_concepts(self.cfg, ["a", "b"])
        a, b = session.secret_concepts.values()
        self.assertNotEqual(a.lower(), b.lower())
        tv, alice, bob = AsyncMock(), AsyncMock(), AsyncMock()
        with (patch.object(main, "load_config", return_value=self.cfg),
              patch.object(main, "get_session", return_value=session),
              patch.dict(main.room_connections, {"TEST": [tv, alice, bob]}),
              patch.dict(main.room_ws_owner, {"TEST": {alice: "a", bob: "b"}})):
            for deadline in (0, 12345):
                session.timer_deadline = deadline
                await main.broadcast("TEST", main.build_state_message("TEST"))
                public = json.dumps(tv.send_json.await_args.args[0])
                self.assertNotIn(a, public)
                self.assertNotIn(b, public)
                self.assertEqual(alice.send_json.await_args.args[0]["secret_concept"], a)
                self.assertEqual(bob.send_json.await_args.args[0]["scenario"]["phone_prompt"], b)
            session.submissions["a"] = {"image": self.entries[0]["image"]}
            restored = main.build_my_state_message("TEST", "a")
            self.assertTrue(restored["my_submission"])
            self.assertEqual(restored["secret_concept"], a)
            self.assertNotIn(b, json.dumps(restored))
            self.assertNotIn(main.build_my_state_message("TEST", "late")["secret_concept"], (a, b))

    async def test_private_hints_then_semantic_comparison_then_reveal(self):
        answer = "Loneliness hiding in a lighthouse"
        call = AsyncMock(side_effect=[
            ({"guesses": [{"title": key, "comment": "Orange!"} for key in "ABC"]}, ""),
            ({"ratings": [{"score": -2}, {"rating": "5/10"}, {"accuracy": 14}]}, ""),
        ])
        other = llm.ART_DECOYS[0]
        with (patch.object(llm, "llm_json_call", call),
              patch.object(llm.random, "shuffle", side_effect=lambda options: options.insert(4, options.pop()))):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": answer, "b": other})
        vision, comparison = [args.args[1] for args in call.await_args_list]
        self.assertEqual(vision["format"], ART_GUESSES_SCHEMA)
        content = vision["messages"][1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], self.entries[0]["image"])
        choices = json.loads(content[0]["text"].splitlines()[1])
        self.assertEqual(len(set(choices.values())), 10)
        self.assertEqual(choices["E"], answer)
        self.assertNotIn("secret_concept", json.dumps(vision))
        self.assertNotIn(other, choices.values())
        self.assertEqual(comparison["format"], ACCURACY_SCHEMA)
        self.assertIn(answer, json.dumps(comparison))
        self.assertIn(choices["C"], json.dumps(comparison))
        self.assertEqual(result["round_points"], {"a": 500, "b": 0})
        batch = llm.build_judging_speak_batch(self.cfg, result, self.entries, "show")
        self.assertNotIn(answer, json.dumps(batch))
        self.assertNotIn("Private hints", json.dumps(batch))
        for key, title in choices.items():
            self.assertEqual(title in json.dumps(batch), key in "ABC")
        items = batch["items"]
        self.assertEqual([i["role"] for i in items], [
            "narrator", "judge_1", "judge_2", "judge_3", "narrator", "narrator"])
        self.assertEqual(items[4]["reveal_for"], "a")
        self.assertEqual(items[5]["points"], 500)
        self.session.current_round = 4
        self.session.show_id = "show"
        self.session.phase = "judging"
        self.session.secret_concepts = {"a": answer}
        self.session.art_scores = {"a": [0, 5, 10]}
        self.assertIsNone(main.art_reveal(self.session, {"player_id": "a", "show_id": "stale"}))
        reveal = main.art_reveal(self.session, {"player_id": "a", "show_id": "show"})
        self.assertIn(answer, reveal["text"])
        self.assertIn("5.0", reveal["text"])

    async def test_art_accuracy_and_artistry_are_scored_separately(self):
        answer = "Time dripping away"
        ratings = dict.fromkeys(ART_VISUAL_CRITERIA, 4)
        call = AsyncMock(return_value=({"judge_reviews": [
            {"judge_id": f"judge_{i}", "guess": answer, "criteria": ratings, "score": 10}
            for i in (3, 1, 2)
        ]}, ""))
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": answer})
        call.assert_awaited_once()
        reviews = result["player_judgments"][0]["judge_reviews"]
        self.assertEqual([r["accuracy"] for r in reviews], [10, 10, 10])
        self.assertEqual([r["score"] for r in reviews], [7, 5.8, 5.8])
        self.assertEqual(result["round_points"], {"a": 620, "b": 0})
        batch = llm.build_judging_speak_batch(self.cfg, result, self.entries)
        self.assertEqual(batch["items"][-2]["reveal_for"], "a")
        self.assertEqual(batch["items"][-1]["points"], 620)
        self.assertNotIn("criteria", json.dumps(batch))

    async def test_wrong_guess_still_earns_art_points_by_judge_name(self):
        cards = self.cfg.cast_cards
        cards[1], cards[3] = cards[3], cards[1]
        ratings = {"originality": 10, "clarity": 8, "execution": 6, "entertainment_value": 4,
                   "accuracy": 10}
        call = AsyncMock(side_effect=[
            ({"reviews": [{"choice": "A", "ratings": ratings} for _ in range(3)]}, ""),
            ({"scores": [0, 0, 0]}, ""),
        ])
        with patch.object(llm, "llm_json_call", call), patch.object(llm.random, "shuffle"):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": "Canned joy"})
        reviews = result["player_judgments"][0]["judge_reviews"]
        self.assertEqual([r["accuracy"] for r in reviews], [0, 0, 0])
        self.assertEqual([r["score"] for r in reviews], [4.8, 5.5, 3.7])
        self.assertEqual(result["round_points"]["a"], 467)
        self.assertEqual([sum(r["weights"].values()) for r in reviews], [10, 10, 10])

    async def test_custom_art_judge_and_partial_ratings(self):
        self.cfg.cast_cards[1].name = "Guest"
        answer = "A bottle of Monday"
        call = AsyncMock(return_value=({"guesses": [
            {"guess": answer, "criteria": {"creativity": 0, "visual_clarity": 0,
                                           "artistic_execution": "unknown"}},
            {"guess": answer}, {"guess": answer},
        ]}, ""))
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": answer})
        reviews = result["player_judgments"][0]["judge_reviews"]
        self.assertEqual(reviews[0]["weights"], {"accuracy": 4, "creativity": 2, "visual_clarity": 1.5,
                                               "artistic_execution": 1.5, "entertainment": 1})
        self.assertEqual([r["score"] for r in reviews], [6.5, 10, 10])

    async def test_legacy_unanimous_guess_gets_full_credit_without_exposing_hints(self):
        answer = "A clock in a puddle"
        choices = llm._art_choices(answer, [answer])
        key = next(k for k, title in choices.items() if title == answer)
        unused = next(title for title in choices.values() if title != answer)
        call = AsyncMock(return_value=({
            "judge_reviews": [
                {"guess": key, "spoken_critique": "That red clock is melting."},
                {"choice": "Option " + key, "comment": "Option B was my second choice."},
                {"guess": answer, "comment": f"I almost picked {unused}"},
            ],
            "rebuttals": [{"text": f"Consider {unused} instead!"}, {"text": "Look at the hands!"}],
        }, ""))
        with (patch.object(llm, "_art_choices", return_value=choices),
              patch.object(llm, "llm_json_call", call)):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": answer})
        call.assert_awaited_once()
        self.assertEqual(result["round_points"]["a"], 1000)
        batch = llm.build_judging_speak_batch(self.cfg, result, self.entries)
        spoken = json.dumps(batch)
        self.assertNotIn(unused, spoken)
        self.assertNotIn("Option B", spoken)
        self.assertIn("Look at the hands!", spoken)
        self.assertEqual(spoken.count(answer), 3)
        self.assertEqual(batch["items"][-2]["reveal_for"], "a")

    def test_arsenal_outcome_thresholds(self):
        for low, high, title in (
            (0, 199, "Catastrophic backfire"),
            (200, 599, "Humiliating defeat"),
            (600, 999, "Heroic failure"),
            (1000, 1399, "Narrow victory"),
            (1400, 1799, "Decisive victory"),
            (1800, 2000, "Spectacular boss annihilation"),
        ):
            for points in (low, high):
                self.assertEqual(llm._arsenal_outcome(points)[0], title)

    async def test_arsenal_weights_and_verdict_are_server_controlled(self):
        ratings = dict.fromkeys(ARSENAL_CRITERIA, 8)
        ratings["weakness_exploitation"] = 2
        data = {"scenario_playout": "A clock flies toward the slug!", "judge_reviews": [
            {"judge_id": f"judge_{i}", "criteria": ratings, "score": 10, "spoken_critique": "Tick!"}
            for i in (3, 1, 2)
        ], "rebuttals": [{"judge_id": "judge_2", "text": "Tock!", "score": 0}]}
        call = AsyncMock(return_value=(data, ""))
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_drawings(self.cfg, 6, self.entries, {"narrator_setup": "Slug"}, {})
        call.assert_awaited_once()
        payload = call.await_args.args[1]
        template = payload["messages"][1]["content"][0]["text"]
        for k in ARSENAL_CRITERIA:
            self.assertIn(f'"{k}"', template)
        player = result["player_judgments"][0]
        reviews = player["judge_reviews"]
        self.assertEqual([[r["weights"][k] for k in ARSENAL_CRITERIA] for r in reviews], [
            [3.5, 3, 1, 2, 0.5], [2.5, 1.5, 3.5, 2, 0.5], [2.5, 1.5, 2, 0.5, 3.5],
        ])
        self.assertEqual([r["score"] for r in reviews], [5.9, 6.5, 6.5])
        self.assertEqual(result["round_points"], {"a": 1260, "b": 0})
        self.assertEqual(player["outcome"], "Narrow victory")
        items = llm.build_judging_speak_batch(self.cfg, result, self.entries)["items"]
        self.assertIn("A clock flies", items[0]["text"])
        self.assertTrue(items[0]["text"].endswith(llm._arsenal_outcome(1260)[1]))
        self.assertTrue(items[-2]["ends_debate"])
        self.assertEqual(items[-1]["display_text"], player["scenario_playout"])
        self.assertIn("Narrow victory", items[-1]["art_label"])
        self.assertIn("Narrow victory! Alice earns 1260 points!", items[-1]["text"])

    async def test_arsenal_custom_judge_aliases_and_missing_rating(self):
        cards = self.cfg.cast_cards
        cards[1], cards[3] = cards[3], cards[1]
        cards[2].name = "Guest"
        data = {"reviews": [{"rating": 0, "ratings": {"weakness_targeting": 14, "effectiveness": 0,
                             "originality": 0, "quality": -5}} for _ in range(3)]}
        with patch.object(llm, "llm_json_call", AsyncMock(return_value=(data, ""))):
            result = await llm.judge_drawings(self.cfg, 6, self.entries, {"narrator_setup": "Clock"}, {})
        player = result["player_judgments"][0]
        reviews = player["judge_reviews"]
        self.assertEqual([r["score"] for r in reviews], [2.5, 3, 3.5])
        self.assertEqual([reviews[1]["weights"][k] for k in ARSENAL_CRITERIA], [3, 2, 2, 1.5, 1.5])
        self.assertEqual(result["round_points"]["a"], 600)
        self.assertEqual(player["outcome"], "Heroic failure")

    async def test_boss_aliases_double_points_and_missing_submission(self):
        call = AsyncMock(side_effect=[
            ({"monster": "The Ice Giant", "weak_spots": ["soup", "jazz"]}, ""),
            ({"players": [{"outcome": "It melts.", "judges": [
                {"comment": "Hot!", "rating": 10} for _ in range(3)]}]}, ""),
        ])
        with patch.object(llm, "llm_json_call", call):
            scenario = await llm.generate_round_scenario(self.cfg, 6)
            result = await llm.judge_drawings(self.cfg, 6, self.entries, scenario, {})
        payload = call.await_args.args[1]
        self.assertEqual(payload["format"], STANDARD_JUDGING_SCHEMA)
        content = payload["messages"][1]["content"]
        for detail in ("The Ice Giant", "soup", "jazz"):
            self.assertIn(detail, scenario["phone_prompt"])
            self.assertIn(detail, content[0]["text"])
        self.assertEqual(content[1]["image_url"]["url"], self.entries[0]["image"])
        self.assertEqual(result["round_points"], {"a": 2000, "b": 0})
        items = llm.build_judging_speak_batch(self.cfg, result, self.entries)["items"]
        self.assertIn("It melts.", items[0]["text"])
        self.assertEqual(items[-1]["points"], 2000)

    async def test_ceremony_and_keep_players(self):
        session = self.session
        session.rounds = [1, 4]
        session.phase = "leaderboard"
        session.round_index = 1
        session.scores = {"a": 200, "b": 700}
        session.recent_judge_lines = ["old"]
        session.recent_scenarios = ["old"]
        players = [{"player_id": e["player_id"], "nickname": e["player_name"],
                    "avatar": e["player_name"] + ".png", "connected": True} for e in self.entries]
        broadcast = AsyncMock()
        with (patch.object(main, "load_config", return_value=self.cfg),
              patch.object(main, "save_config"), patch.object(main, "ensure_joke_loop"),
              patch.object(main, "get_session", return_value=session),
              patch.dict(main.room_players, {"TEST": players}),
              patch.object(main, "broadcast", broadcast),
              patch.object(llm, "llm_json_call", AsyncMock(return_value=(None, "")))):
            await main._advance_round("TEST")
            self.assertEqual(session.phase, "finished")
            items = broadcast.await_args.args[1]["items"]
            self.assertEqual([i["role"] for i in items], ["narrator", "judge_1", "judge_2", "judge_3"])
            self.assertIn("Bob", items[0]["text"])
            self.assertIn("Alice", items[2]["text"])
            await main._play_again("TEST")
            self.assertEqual(session.phase, "idle")
            self.assertEqual(session.round_index, 0)
            self.assertFalse(session.scores or session.recent_judge_lines or session.recent_scenarios)
            self.assertEqual([p["avatar"] for p in main.room_players["TEST"]], ["Alice.png", "Bob.png"])
            self.assertFalse(self.cfg.game_started)
