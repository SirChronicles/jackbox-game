from typing import List, Optional

from pydantic import BaseModel, Field


class CastCard(BaseModel):
    name: str
    voice: str
    prompt: str


class GameConfig(BaseModel):
    llm_base_url: str = "http://192.168.1.101:11434/v1"
    llm_model: str = "gemma4-26b-game:latest"
    tts_base_url: str = "http://192.168.1.101:8880/v1"
    cast_cards: List[CastCard] = [
        CastCard(
            name="Narrator",
            voice="bm_george",
            prompt="Straight-man game show host who introduces rounds, reads prompts, and keeps the show moving without scoring.",
        ),
        CastCard(
            name="Simon the Cynic",
            voice="bm_lewis",
            prompt="Comically mean, overly critical, never impressed, points out every tiny flaw.",
        ),
        CastCard(
            name="Professor Pretentious",
            voice="bf_emma",
            prompt="Takes everything way too seriously, over-analyzes crude drawings and silly answers as high-brow avant-garde art.",
        ),
        CastCard(
            name="Captain Chaos",
            voice="af_heart",
            prompt="Unpredictable wildcard who scores based on bizarre personal criteria, snacks, or vibes.",
        ),
    ]
    grated_mode: bool = False
    round_timer_seconds: int = 60
    drawing_timer_seconds: int = 30
    rounds_enabled: List[bool] = [True, True, True, True, True, True]
    game_started: bool = False


class LLMModelsResponse(BaseModel):
    models: List[str]


class ServiceStatus(BaseModel):
    ok: bool
    detail: str


class TestConnectionsResponse(BaseModel):
    llm: ServiceStatus
    tts: ServiceStatus


class TTSRequest(BaseModel):
    text: Optional[str] = None
    voice: str = "bm_george"
    role: Optional[str] = None


# ---------------------------------------------------------------------------
# Judging schemas
#
# Server-side LLM judging (when implemented) must return JSON conforming to
# these schemas; the spoken lines are then emitted to the lobby as
# speak / speak_batch messages for the Kokoro TTS queue in static/lobby.js.
# A review whose item carries an "interrupt" flag (true) belongs to a live
# argument between two judges: the client is allowed to play it on top of
# the clip currently on air. All other clips must never overlap.
# ---------------------------------------------------------------------------

# Rebuttals are dialogue only. Keep votes, guesses and scores in judge_reviews.
MAX_REBUTTALS = 5  # Three initial reviews plus up to five replies.
REBUTTALS_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": MAX_REBUTTALS,
    "items": {
        "type": "object",
        "properties": {
            "judge_id": {"type": "string", "enum": ["judge_1", "judge_2", "judge_3"]},
            "spoken_critique": {"type": "string", "description": "A heated reply to the previous judge, at most 14 words."},
            "interrupt": {"type": "boolean"},
        },
        "required": ["judge_id", "spoken_critique"],
    },
}

STANDARD_JUDGING_SCHEMA = {
    "type": "object",
    "properties": {
        "narrator_intro": {
            "type": "string",
            "description": "1-2 sentences from the Narrator introducing the judging results.",
        },
        "player_judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "player_id": {"type": "string"},
                    "player_name": {"type": "string"},
                    "censored_by_g_rated": {"type": "boolean"},
                    "scenario_playout": {
                        "type": "string",
                        "description": (
                            "50-100 words from the Narrator: a comedic 'what would actually happen' "
                            "play-out of the round's scenario if this player did exactly what they wrote. "
                            "If they submitted nothing, play out the funny consequences of them doing "
                            "nothing at all. Spoken style, no stage directions, no quotes."
                        ),
                    },
                    "rebuttals": REBUTTALS_SCHEMA,
                    "judge_reviews": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "properties": {
                                "judge_id": {
                                    "type": "string",
                                    "enum": ["judge_1", "judge_2", "judge_3"],
                                },
                                "spoken_critique": {
                                    "type": "string",
                                    "description": "Max 25 words. React to the submission and argue or banter with at least one other judge.",
                                },
                                "score": {"type": "integer", "minimum": 0, "maximum": 10},
                                "interrupt": {
                                    "type": "boolean",
                                    "description": "True when this review interrupts a live argument between judges.",
                                },
                            },
                            "required": ["judge_id", "spoken_critique", "score"],
                        },
                    },
                },
                "required": [
                    "player_id",
                    "player_name",
                    "censored_by_g_rated",
                    "scenario_playout",
                    "judge_reviews",
                    "rebuttals",
                ],
            },
        },
        "narrator_outro": {
            "type": "string",
            "description": "1 punchy wrap-up sentence from the Narrator transitioning to the scoreboard.",
        },
    },
    "required": ["narrator_intro", "player_judgments", "narrator_outro"],
}

# ---------------------------------------------------------------------------
# Round scenario schema
#
# Each Text Round (1, 3, 5) is introduced by a structured LLM call that must
# return JSON conforming to this schema. The narrator reads `narrator_setup`
# out loud on the TV; `short_prompt_for_phones` is the compact version shown
# on the players' phones.
# ---------------------------------------------------------------------------

ROUND_PROMPT_SCHEMA = {
    "type": "object",
    "properties": {
        "round_title": {
            "type": "string",
            "description": "Short punchy title for the round, e.g. 'Crisis Mode'.",
        },
        "narrator_setup": {
            "type": "string",
            "description": "1-3 sentences the Narrator reads out loud to set up the scenario. Spoken style, no stage directions, no quotes.",
        },
        "short_prompt_for_phones": {
            "type": "string",
            "description": "1-2 sentences shown on the players' phones: what they must write. Clear and direct.",
        },
    },
    "required": ["round_title", "narrator_setup", "short_prompt_for_phones"],
}

BRAWL_JUDGING_SCHEMA = {
    "type": "object",
    "properties": {
        "narrator_intro": {
            "type": "string",
            "description": "1-2 sentences introducing the two fighters based on visual details in their drawings.",
        },
        "rebuttals": REBUTTALS_SCHEMA,
        "judge_reviews": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "judge_id": {
                        "type": "string",
                        "enum": ["judge_1", "judge_2", "judge_3"],
                    },
                    "spoken_critique": {
                        "type": "string",
                        "description": "Max 30 words describing how the two drawings fight and arguing with another judge.",
                    },
                    "picked_winner_id": {"type": "string"},
                    "interrupt": {
                        "type": "boolean",
                        "description": "True when this review interrupts a live argument between judges.",
                    },
                },
                "required": ["judge_id", "spoken_critique", "picked_winner_id"],
            },
        },
        "overall_winner_id": {"type": "string", "description": "Exact player ID of the victorious fighter"},
        "narrator_outro": {
            "type": "string",
            "description": "1 sentence declaring the winner of the brawl.",
        },
    },
    "required": ["narrator_intro", "judge_reviews", "rebuttals", "overall_winner_id", "narrator_outro"],
}

# ---------------------------------------------------------------------------
# Score commentary schema
#
# One short spoken line the Narrator says right before the animated
# leaderboard is revealed, grounded in the factual scoreboard data.
# ---------------------------------------------------------------------------

SCORE_COMMENTARY_SCHEMA = {
    "type": "object",
    "properties": {
        "line": {
            "type": "string",
            "description": "ONE short spoken line (max 25 words) commenting on the scoreboard before the reveal. Spoken style, no stage directions, no quotes.",
        },
    },
    "required": ["line"],
}


class JoinMessage(BaseModel):
    type: str = "join"
    nickname: str
    avatar: str = ""


class StartGameMessage(BaseModel):
    type: str = "start_game"

# Separate contracts keep the blind vision request independent of the answer.
CONCEPTS_SCHEMA = {
    "type": "object",
    "properties": {"concepts": {"type": "array", "items": {"type": "string"}}},
    "required": ["concepts"],
}

BLIND_GUESSES_SCHEMA = {
    "type": "object",
    "properties": {
        "rebuttals": REBUTTALS_SCHEMA,
        "judge_reviews": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "judge_id": {"type": "string", "enum": ["judge_1", "judge_2", "judge_3"]},
                    "guess": {"type": "string"},
                    "spoken_critique": {"type": "string"},
                },
                "required": ["judge_id", "guess", "spoken_critique"],
            },
        },
    },
    "required": ["judge_reviews", "rebuttals"],
}

ACCURACY_SCHEMA = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "integer", "minimum": 0, "maximum": 10},
        },
    },
    "required": ["scores"],
}

BOSS_SCHEMA = {
    "type": "object",
    "properties": {
        "boss": {"type": "string"},
        "weaknesses": {
            "type": "array", "minItems": 2, "maxItems": 3, "items": {"type": "string"},
        },
    },
    "required": ["boss", "weaknesses"],
}

FINALE_SCHEMA = {
    "type": "object",
    "properties": {role: {"type": "string"} for role in ("narrator", "judge_1", "judge_2", "judge_3")},
    "required": ["narrator", "judge_1", "judge_2", "judge_3"],
}
