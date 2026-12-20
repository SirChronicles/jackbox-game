import asyncio
import base64
import io
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

import llm_service as llm
import main
from schemas import BRAWL_CRITERIA, BRAWL_JUDGING_SCHEMA, GameConfig


def drawing(color):
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class BrawlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.entries = [
            {"player_id": str(i + 10), "player_name": color, "image": drawing(color), "text": ""}
            for i, color in enumerate(["red", "blue", "green"])
        ]

    def test_aliases_and_fallback(self):
        pair = self.entries[:2]
        for alias in ("11", "Blue", "fighter_2"):
            result = llm._normalize_brawl({"winner_id": alias, "reviews": [{"comment": "Blue!"}]}, pair)
            self.assertEqual(result["winner_id"], "11")
            self.assertEqual(result["judge_reviews"][0]["spoken_critique"], "Blue!")
        self.assertEqual(len(llm._normalize_brawl({}, pair)["judge_reviews"]), 3)
        self.assertTrue(main.valid_drawing(pair[0]["image"]))
        self.assertFalse(main.valid_drawing(pair[0]["image"][:80]))

    def test_weighted_majority_beats_margin_and_model_pick(self):
        # Two narrow votes for red beat a 10-0 vote for blue.
        rows = [{"judge_id": f"judge_{i}", "fighter_1": dict.fromkeys(BRAWL_CRITERIA, red),
                 "fighter_2": dict.fromkeys(BRAWL_CRITERIA, blue), "picked_winner_id": "blue"}
                for i, red, blue in [(3, 0, 10), (1, 7, 6), (2, 5, 4)]]
        result = llm._normalize_brawl({"judge_reviews": rows, "winner_id": "blue"}, self.entries[:2])
        self.assertEqual(result["winner_id"], "10")
        reviews = result["judge_reviews"]
        self.assertEqual([r["picked_winner_id"] for r in reviews], ["10", "10", "11"])
        self.assertEqual(reviews[0]["weights"], dict.fromkeys(BRAWL_CRITERIA, 2))
        self.assertEqual(reviews[0]["scores"], {"10": 7, "11": 6})

    async def test_personality_weights_apply_to_both_fighters_and_all_matches(self):
        cfg = GameConfig()
        entries = self.entries + [dict(self.entries[0], player_id="13", player_name="gold")]
        first = dict.fromkeys(BRAWL_CRITERIA, 0)
        first["drawing_quality"] = 10
        second = dict.fromkeys(BRAWL_CRITERIA, 0)
        second["entertainment"] = 9
        reviews = [dict(judge_id=f"judge_{i}", fighter_1=first, fighter_2=second) for i in (3, 2, 1)]
        preference = {"favor": "entertainment", "reduce": "drawing_quality", "shift": 9}
        data = {"judge_preferences": {"judge_3": preference, "judge_2": preference}, "judge_reviews": reviews}
        call = AsyncMock(side_effect=[(data, ""), ({"judge_reviews": reviews}, "")])
        with patch.object(llm, "llm_json_call", call), patch.object(llm.random, "shuffle"):
            result = await llm.judge_brawls(cfg, entries, {"narrator_setup": "Draw a fighter!"})
        self.assertEqual(call.await_count, 2)
        self.assertEqual(result["round_points"], {"10": 250, "11": 1000, "12": 250, "13": 1000})
        for match in result["brawls"]:
            neutral, *biased = match["judge_reviews"]
            self.assertEqual(list(neutral["scores"].values()), [2, 1.8])
            for judge in biased:
                self.assertEqual(list(judge["scores"].values()), [0.2, 3.42])
                self.assertAlmostEqual(sum(judge["weights"].values()), 10)

    def test_split_votes_and_incomplete_ratings(self):
        rows = [{"fighter_1": dict.fromkeys(BRAWL_CRITERIA, a), "fighter_2": dict.fromkeys(BRAWL_CRITERIA, b)}
                for a, b in [(8, 5), (6, 7), (9, 9)]]
        data = {"reviews": rows, "winner_id": "blue"}
        result = llm._normalize_brawl(data, self.entries[:2])
        self.assertEqual(result["winner_id"], "10")
        self.assertIsNone(result["judge_reviews"][2]["picked_winner_id"])
        rows[0]["fighter_1"] = dict.fromkeys(BRAWL_CRITERIA, 6)
        with patch.object(llm.random, "choice", return_value=self.entries[0]) as coin:
            result = llm._normalize_brawl(data, self.entries[:2])
        coin.assert_called_once()
        self.assertIn("coin toss", result["narrator_outro"])
        for invalid in (None, "unknown", float("nan")):
            rows[0]["fighter_2"]["entertainment"] = invalid
            result = llm._normalize_brawl(data, self.entries[:2])
            self.assertIsNone(result["judge_reviews"][0]["picked_winner_id"])
            self.assertEqual(result["winner_id"], "11")

    async def test_match_and_bye(self):
        cfg = GameConfig()
        call = AsyncMock(return_value=({"overall_winner_id": "fighter_2"}, ""))
        with patch.object(llm, "llm_json_call", call):
            result = await llm.judge_brawls(cfg, self.entries, {"narrator_setup": "Draw!"})
        call.assert_awaited_once()
        payload = call.await_args.args[1]
        self.assertEqual(payload["format"], BRAWL_JUDGING_SCHEMA)
        self.assertFalse(payload["think"])
        self.assertEqual(payload["reasoning_effort"], "none")
        content = payload["messages"][1]["content"]
        batch = llm.build_judging_speak_batch(cfg, result, self.entries, "show")
        items = batch["items"]
        pair = items[0]["fighters"]
        self.assertEqual([part["image_url"]["url"] for part in content[1:]], [p["image"] for p in pair])
        self.assertEqual([i["role"] for i in items[1:4]], ["judge_1", "judge_2", "judge_3"])
        self.assertEqual(items[4]["winner_id"], pair[1]["player_id"])
        self.assertEqual(sorted(result["round_points"].values()), [250, 625, 1000])

    async def test_timer_and_reconnect(self):
        session = main.GameSession("TEST")
        session.rounds = [2]
        cfg = GameConfig(drawing_timer_seconds=42)
        with (patch.object(main, "get_session", return_value=session),
              patch.object(main, "load_config", return_value=cfg),
              patch.dict(main.room_connections, {"TEST": [object()]}),
              patch.object(main, "broadcast", AsyncMock()),
              patch.object(llm, "llm_json_call", AsyncMock(return_value=({"setup": "Draw!"}, "")))):
            task = asyncio.create_task(main._start_round("TEST"))
            await asyncio.sleep(0)
            self.assertEqual(session.timer_deadline, 0)
            session.submissions["10"] = {"image": self.entries[0]["image"]}
            session.narrator_done_event.set()
            await asyncio.wait_for(task, 1)
            state = main.build_my_state_message("TEST", "10")
            session.cancel_timer()
            self.assertEqual(state["round_mode"], "drawing")
            self.assertEqual(state["round_timer_seconds"], 42)
            self.assertGreater(state["timer_deadline"], 0)
            self.assertEqual(state["scenario"]["phone_prompt"], "Draw!")
            self.assertIs(state["my_submission"], True)
