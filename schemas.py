from copy import deepcopy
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

_JUDGING_BASE_SCHEMA = {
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
                                "interrupt": {
                                    "type": "boolean",
                                    "description": "True when this review interrupts a live argument between judges.",
                                },
                            },
                            "required": ["judge_id", "spoken_critique", "criteria"],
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

# Each weighted round has a ten-point budget per judge.
CRISIS_CRITERIA = ("entertainment", "creativity", "effectiveness", "realism", "relevance")
ALIBI_CRITERIA = ("entertainment", "creativity", "believability", "persuasiveness", "relevance")
RUIN_CRITERIA = ("humour", "originality", "mood_destruction", "relevance", "delivery")
ARSENAL_CRITERIA = ("weakness_exploitation", "combat_effectiveness", "creativity", "drawing_quality", "entertainment")
BRAWL_CRITERIA = ("visual_creativity", "drawing_quality", "combat_effectiveness", "entertainment", "prompt_adherence")
MAX_WEIGHT_SHIFT = 1.8


def _preferences_schema(criteria):
    preference = {
        "type": "object",
        "properties": {
            "favor": {"type": "string", "enum": [*criteria, "none"]},
            "reduce": {"type": "string", "enum": [*criteria, "none"]},
            "shift": {"type": "number", "minimum": 0, "maximum": MAX_WEIGHT_SHIFT},
        },
        "required": ["favor", "reduce", "shift"],
    }
    roles = ["judge_1", "judge_2", "judge_3"]
    return {
        "type": "object", "properties": dict.fromkeys(roles, preference), "required": roles,
    }


def _ratings_schema(criteria):
    return {
        "type": "object",
        "properties": {key: {"type": "integer", "minimum": 0, "maximum": 10} for key in criteria},
        "required": list(criteria),
    }


def _weighted_judging_schema(criteria):
    schema = deepcopy(_JUDGING_BASE_SCHEMA)
    player = schema["properties"]["player_judgments"]["items"]
    if criteria == ARSENAL_CRITERIA:
        player["properties"]["scenario_playout"]["description"] = (
            "One short sentence describing the drawn weapon's attack before impact. Leave the outcome to the server."
        )
    else:
        schema["properties"]["judge_preferences"] = _preferences_schema(criteria)
        schema["required"].append("judge_preferences")
    review = player["properties"]["judge_reviews"]["items"]
    review["properties"]["criteria"] = _ratings_schema(criteria)
    return schema


STANDARD_JUDGING_SCHEMA = _weighted_judging_schema(ARSENAL_CRITERIA)
CRISIS_JUDGING_SCHEMA = _weighted_judging_schema(CRISIS_CRITERIA)
ALIBI_JUDGING_SCHEMA = _weighted_judging_schema(ALIBI_CRITERIA)
RUIN_JUDGING_SCHEMA = _weighted_judging_schema(RUIN_CRITERIA)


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
        "judge_preferences": _preferences_schema(BRAWL_CRITERIA),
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
                    "fighter_1": _ratings_schema(BRAWL_CRITERIA),
                    "fighter_2": _ratings_schema(BRAWL_CRITERIA),
                    "interrupt": {
                        "type": "boolean",
                        "description": "True when this review interrupts a live argument between judges.",
                    },
                },
                "required": ["judge_id", "spoken_critique", "fighter_1", "fighter_2"],
            },
        },
    },
    "required": ["judge_preferences", "narrator_intro", "judge_reviews", "rebuttals"],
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

# Abstract Art uses private letter selections. Only the scorer gets the answer key.
CONCEPTS_SCHEMA = {
    "type": "object",
    "properties": {"concepts": {"type": "array", "items": {"type": "string"}}},
    "required": ["concepts"],
}

ART_CHOICE_KEYS = "ABCDEFGHIJ"
ART_VISUAL_CRITERIA = ("creativity", "visual_clarity", "artistic_execution", "entertainment")
ART_GUESSES_SCHEMA = {
    "type": "object",
    "properties": {
        "rebuttals": REBUTTALS_SCHEMA,
        "judge_reviews": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "judge_id": {"type": "string", "enum": ["judge_1", "judge_2", "judge_3"]},
                    "guess": {"type": "string", "enum": list(ART_CHOICE_KEYS)},
                    "criteria": _ratings_schema(ART_VISUAL_CRITERIA),
                    "spoken_critique": {"type": "string"},
                },
                "required": ["judge_id", "guess", "criteria", "spoken_critique"],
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
