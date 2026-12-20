import json
import unittest
from unittest.mock import AsyncMock, patch

import llm_service as llm
import main
from schemas import ACCURACY_SCHEMA, BLIND_GUESSES_SCHEMA, GameConfig, STANDARD_JUDGING_SCHEMA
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

    async def test_blind_request_then_semantic_comparison_then_reveal(self):
        answer = "Loneliness hiding in a lighthouse"
        call = AsyncMock(side_effect=[
            ({"guesses": [{"title": title, "comment": "Orange!"} for title in ("Fire", "Sun", "Isolation")]}, ""),
            ({"ratings": [{"score": -2}, {"rating": "5/10"}, {"accuracy": 14}]}, ""),
        ])
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_drawings(self.cfg, 4, self.entries, {}, {"a": answer})
        blind, comparison = [args.args[1] for args in call.await_args_list]
        self.assertEqual(blind["format"], BLIND_GUESSES_SCHEMA)
        self.assertEqual(blind["messages"][1]["content"][1]["image_url"]["url"], self.entries[0]["image"])
        self.assertNotIn(answer, json.dumps(blind))
        self.assertEqual(comparison["format"], ACCURACY_SCHEMA)
        self.assertIn(answer, json.dumps(comparison))
        self.assertIn("Isolation", json.dumps(comparison))
        self.assertEqual(result["round_points"], {"a": 500, "b": 0})
        batch = llm.build_judging_speak_batch(self.cfg, result, self.entries, "show")
        self.assertNotIn(answer, json.dumps(batch))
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
